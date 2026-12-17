"""Entry point: one process, two listeners.

The gateway port is the only one meant to be reachable from outside; the
management port is separate so it never has to be published at all. Both are
served from a single process so they share one SQLite connection and one
in-memory view of what is currently in flight.
"""

from __future__ import annotations

import asyncio
import ipaddress
import os
import sys

import uvicorn

import admin
import gateway
import store


def env_bool(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def env(name: str, default=None, cast=str):
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    return cast(v)


def main() -> int:
    admin_key = os.environ.get("ADMIN_KEY", "")
    if len(admin_key) < 16:
        # Refuse to start rather than come up with a weak or absent admin
        # credential: the management plane can mint keys for the whole stack.
        print("ADMIN_KEY must be set and at least 16 characters", file=sys.stderr)
        return 2

    data_dir = env("DATA_DIR", "/var/lib/llm-gate")
    os.makedirs(data_dir, exist_ok=True)
    files = store.paths(data_dir)
    conn = store.connect(data_dir)
    blobs = store.BlobStore(conn, files["blobs"])

    trusted = [
        ipaddress.ip_network(c.strip(), strict=False)
        for c in env("TRUSTED_PROXIES", "127.0.0.1/32").split(",") if c.strip()
    ]

    engine = env("ENGINE_BASE")
    if engine is None and env("VLLM_BASE") is not None:
        engine = env("VLLM_BASE")
        print("VLLM_BASE is deprecated: rename it to ENGINE_BASE", flush=True)

    cfg = {
        # The engine: any OpenAI-compatible server (vLLM, SGLang, llama.cpp).
        "engine_base": engine or "http://localhost:8000",
        # Optional upstream for /v1/messages and the Responses API, such as a
        # layer that runs server-side tools. Unset: those go to the engine.
        "agentic_base": env("AGENTIC_BASE"),
        # Optional speech services. Unset: their paths are not forwarded.
        "stt_base": env("STT_BASE"),
        "tts_base": env("TTS_BASE"),
        # Optional credential for each upstream, sent as a bearer token.
        # Unset: requests to it carry no auth.
        "engine_api_key": env("ENGINE_API_KEY", cast=str.strip),
        "agentic_api_key": env("AGENTIC_API_KEY", cast=str.strip),
        "stt_api_key": env("STT_API_KEY", cast=str.strip),
        "tts_api_key": env("TTS_API_KEY", cast=str.strip),
        # Model logged for a realtime session whose client names none.
        "stt_default_model": env("STT_DEFAULT_MODEL"),
        "trusted_proxies": trusted,
        # Names that always mean the model the engine serves now (see
        # gateway.MODEL_ALIASES), so clients need no edit when it changes.
        "model_aliases": [a.strip() for a in
                          env("MODEL_ALIASES", "").split(",")
                          if a.strip()],
        # 128 MiB: Claude Code resends every live image on every turn, so a
        # long session with screenshots grows large.
        "max_body": env("MAX_BODY_BYTES", 128 * 1024 * 1024, int),
        # How much of a response is kept for the log. Responses here average
        # ~900 output tokens, so this is generous.
        "max_capture": env("MAX_CAPTURE_BYTES", 8 * 1024 * 1024, int),
        "admin_key": admin_key,
        "db_files": files,
        # Off by default so the no-rewriting rule holds unless a deployment
        # explicitly opts out of it.
        "inject_stream_usage": env_bool("INJECT_STREAM_USAGE", False),
        # Claude Code auto mode verdicts from the served model (safeguards.py).
        # Off means replies carry no verdicts and auto mode denies every
        # action that needs one.
        "safeguards_classifier": env_bool("SAFEGUARDS_CLASSIFIER", True),
        "safeguards_timeout": env("SAFEGUARDS_TIMEOUT_S", 30.0, float),
        "price_in": env("PRICE_IN_PER_MTOK", 3.0, float),
        "price_cached": env("PRICE_CACHED_PER_MTOK", 0.3, float),
        "price_out": env("PRICE_OUT_PER_MTOK", 15.0, float),
    }

    gateway_app = gateway.build(conn, blobs, cfg)
    # The stats view reports live concurrency, which only the gateway knows.
    cfg["inflight_ref"] = _inflight_getter(gateway_app)
    admin_app = admin.build(conn, blobs, cfg)

    gw_port = env("GATEWAY_PORT", 3032, int)
    adm_port = env("ADMIN_PORT", 3033, int)
    gw_host = env("GATEWAY_HOST", "0.0.0.0")
    adm_host = env("ADMIN_HOST", "0.0.0.0")

    async def run() -> None:
        servers = [
            uvicorn.Server(uvicorn.Config(
                gateway_app, host=gw_host, port=gw_port, log_level="warning",
                # No limit on concurrent connections here; per-key concurrency
                # is enforced in the gateway where it can be attributed.
                timeout_keep_alive=75, access_log=False, h11_max_incomplete_event_size=256 * 1024,
                # wsproto: this pinned uvicorn predates the websockets 14+ API,
                # and websockets is installed only as the upstream client.
                ws="wsproto", ws_max_size=16 * 1024 * 1024)),
            uvicorn.Server(uvicorn.Config(
                admin_app, host=adm_host, port=adm_port, log_level="warning",
                access_log=False)),
        ]
        routes = [f"{cfg['engine_base']} (engine)"]
        for name, label in (("agentic_base", "messages"), ("stt_base", "stt"),
                            ("tts_base", "tts")):
            if cfg[name]:
                routes.append(f"{cfg[name]} ({label})")
        print(f"gateway on {gw_host}:{gw_port} -> " + " / ".join(routes), flush=True)
        print(f"management on {adm_host}:{adm_port}", flush=True)
        if cfg["model_aliases"]:
            print("model aliases for the served model: "
                  + ", ".join(cfg["model_aliases"]), flush=True)
        if cfg["safeguards_classifier"]:
            print("auto mode safeguards classified by the served model "
                  f"(timeout {cfg['safeguards_timeout']:.0f} s)", flush=True)
        if cfg["inject_stream_usage"]:
            print("stream_options.include_usage injected on the OpenAI paths "
                  "(INJECT_STREAM_USAGE=true)", flush=True)
        await asyncio.gather(*(s.serve() for s in servers))

    asyncio.run(run())
    return 0


def _inflight_getter(app):
    """The Gateway instance is captured in the route's closure; reach it once
    at startup so the stats endpoint can read live concurrency."""
    for cell in (app.routes[0].endpoint.__closure__ or ()):
        obj = cell.cell_contents
        if isinstance(obj, gateway.Gateway):
            return lambda: obj.limits.inflight
    return lambda: {}


if __name__ == "__main__":
    raise SystemExit(main())
