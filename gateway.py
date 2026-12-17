"""The authenticated path. Everything a client sends goes through here.

Two invariants hold this file together, and both come from debugging this
exact stack:

1. THE REQUEST BODY IS NEVER MODIFIED. The client's bytes are forwarded
   verbatim and a separate parsed copy is used for logging. The engine renders
   the prompt from the parsed body through the chat template, so adding,
   removing or reordering a single system block rewrites the prompt prefix and
   the whole conversation is prefilled again on every turn, which defeats the
   prefix cache.

   Three narrow exceptions, all outside the prompt: stream_options injection
   on the OpenAI paths (opt-in), dropping an unknown thinking.display on
   /v1/messages (see THINKING_DISPLAY_OK), and replacing a model alias with
   the name the engine serves (see MODEL_ALIASES). None of these fields
   reaches the chat template, so the rendered prompt and its cached prefix
   are unchanged.

2. THE RESPONSE IS NEVER BUFFERED. Chunks go out as they arrive and are
   copied aside for logging. Buffering an SSE stream is what makes Claude
   Code sit on "Waiting for API response".

   One exception, for Claude Code auto mode (see safeguards.py): when a
   /v1/messages request carries `safeguards`, the final message_delta frame
   is held while the served model judges the reply's tool calls, and a
   non-streamed reply is held whole. Every other frame still goes out as it
   arrives.

Failure is closed: anything unexpected in the auth path returns an error and
forwards nothing.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import hmac
import ipaddress
import json
import math
import secrets
import time

import httpx
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.requests import HTTPConnection, Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketState
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed

import safeguards
import store as store_mod

# Hop-by-hop headers plus the ones httpx must set itself.
DROP_REQ = {
    "host", "content-length", "connection", "keep-alive", "transfer-encoding",
    "te", "trailer", "upgrade", "proxy-authorization", "proxy-connection",
    "expect", "accept-encoding",
    # Client credentials stop here: an upstream must never receive a key
    # belonging to this proxy's trust domain. If it needs auth of its own,
    # upstream_auth() adds the key configured for it.
    "x-api-key", "authorization",
}
DROP_RESP = {
    "content-length", "connection", "keep-alive", "transfer-encoding",
    "te", "trailer", "upgrade", "content-encoding",
}

# Paths that go to the messages upstream (AGENTIC_BASE), when one is
# configured, so a layer that runs server-side tools can sit in front of the
# engine. Everything else allowed goes straight to the engine.
AGENTIC_PREFIXES = ("/v1/messages", "/v1/responses", "/v1/conversations")
# Paths where stream_options is a valid field.
OPENAI_STREAM_PATHS = ("/v1/chat/completions", "/v1/completions")
# thinking.display values SGLang 0.5.22/0.5.23 accept. Claude Code's auto mode
# classifier sends "updates", which those versions reject with a 400 before
# doing anything else; SGLang never acts on display anyway (it only logs it).
# Fixed upstream in sglang#45129, first released in 0.5.24: remove this
# workaround once no supported engine version needs it.
THINKING_DISPLAY_OK = ("summarized", "omitted")

# Speech-to-text (STT_BASE, any OpenAI-compatible transcription service).
# Exact paths rather than a /v1/audio prefix, since text-to-speech can live on
# a different upstream.
STT_PATHS = ("/v1/audio/transcriptions",)
# Text-to-speech (TTS_BASE). The response is audio, so it is logged as a
# playable blob instead of text.
TTS_PATHS = ("/v1/audio/speech",)
# The voices that service offers. Not part of OpenAI's API, but many clients
# ask here to fill their voice menu. Read only: some services also accept
# POST, to add voices, and that is not forwarded.
TTS_VOICES_PATH = "/v1/audio/voices"
# Token counting only tokenizes, it never generates, so it is exempt from the
# per-minute and concurrency limits. Claude Code fires dozens of these in the
# same second when it resumes a conversation, which would exhaust the minute
# and get the real /v1/messages turn that follows refused with 429.
UNLIMITED_PATHS = TTS_PATHS + (TTS_VOICES_PATH, "/v1/messages/count_tokens")
SPEECH_MEDIA = {"mp3": "audio/mpeg", "opus": "audio/ogg", "aac": "audio/aac",
                "flac": "audio/flac", "wav": "audio/wav", "pcm": "audio/pcm"}
# Realtime transcription over WebSocket, relayed to the same stt stack.
REALTIME_PATH = "/v1/realtime"
# Browsers cannot set headers on a WebSocket, so OpenAI's protocol carries the
# key as a subprotocol. It is consumed here and never forwarded.
KEY_SUBPROTOCOL = "openai-insecure-api-key."
SESSION_UPDATES = ('"session.update"', '"transcription_session.update"')
# Realtime audio kept for the log, per session. 64 MiB is ~23 min of 24 kHz
# pcm16; past it the WAV is cut and the transcripts still cover everything.
REALTIME_CAPTURE_MAX = 64 * 1024 * 1024

# Model aliases (cfg["model_aliases"], MODEL_ALIASES in the environment):
# names that always mean "whatever the engine serves right now". Each engine
# profile serves its real model name, so clients that name an alias never need
# an edit when the model changes. /v1/models lists the real name first and then
# every alias with the same metadata, for clients that only accept a name they
# can see in the list. The served name is read from the engine's /v1/models and
# kept for SERVED_TTL_S; a 404 from the engine drops it, so a profile switch is
# picked up on the next request.
SERVED_TTL_S = 10.0

# Engine paths (ENGINE_BASE). Each entry allows the path itself and anything
# below it, never a longer name that merely starts the same way.
ENGINE_PREFIXES = (
    "/v1/chat/completions", "/v1/completions", "/v1/embeddings", "/v1/models",
    "/metrics", "/tokenize", "/detokenize", "/version", "/health", "/ping",
    "/v1/score", "/v1/rerank", "/pooling", "/classify",
)


def clean_path(path: str) -> str | None:
    """The path as the upstream will see it: '.' and '..' segments resolved
    and repeated slashes collapsed. The HTTP client resolves dot segments when
    it builds the upstream URL, so routing on the raw path would let
    /v1/models/../../anything past the allow-list. None when the path climbs
    above the root or carries characters no legitimate API path has."""
    if not path.startswith("/") or "\\" in path or "\x00" in path:
        return None
    out: list[str] = []
    for seg in path.split("/")[1:]:
        if seg in ("", "."):
            continue
        if seg == "..":
            if not out:
                return None
            out.pop()
            continue
        out.append(seg)
    clean = "/" + "/".join(out)
    if out and path.endswith("/"):
        clean += "/"
    return clean


def _under(path: str, prefixes) -> bool:
    return any(path == p or path.startswith(p.rstrip("/") + "/") for p in prefixes)


def multipart_field(raw: bytes, content_type: str, name: str,
                    limit: int = 256) -> str | None:
    """Read one small text field from a multipart/form-data body without
    touching the bytes that get forwarded. Audio uploads carry `model` as a
    form field, which is how the log learns the model. File parts are
    skipped; anything malformed, or a field sent more than once, yields
    None."""
    if not content_type.lower().startswith("multipart/form-data"):
        return None
    boundary = None
    for param in content_type.split(";")[1:]:
        k, _, v = param.strip().partition("=")
        if k.lower() == "boundary":
            boundary = v.strip('"')
    if not boundary:
        return None
    wanted = f'name="{name}"'.encode()
    found = None
    for part in raw.split(b"--" + boundary.encode()):
        head, sep, value = part.partition(b"\r\n\r\n")
        if not sep or wanted not in head or b"filename=" in head:
            continue
        if found is not None:
            # Servers disagree on which copy wins, so neither is believed.
            return None
        value = value[:-2] if value.endswith(b"\r\n") else value
        if len(value) > limit:
            return None
        found = value.decode("utf-8", "replace").strip()
    return found


def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def new_key() -> tuple[str, str, str]:
    """Return (full key, display prefix, hash). The full key is shown once."""
    full = "sk-gate-" + secrets.token_urlsafe(32)
    return full, full[:16], sha256_hex(full)


class Limits:
    """In-process concurrency counters. This is the limit that actually
    protects the engine: a single GPU serves a handful of sequences and its
    KV pool holds only a few long contexts, so a key running several long
    conversations at once evicts everyone else's cache."""

    def __init__(self):
        self.inflight: dict[int, int] = {}
        self.lock = asyncio.Lock()

    async def acquire(self, key_id: int, cap: int | None) -> bool:
        async with self.lock:
            cur = self.inflight.get(key_id, 0)
            if cap is not None and cur >= cap:
                return False
            self.inflight[key_id] = cur + 1
            return True

    async def release(self, key_id: int) -> None:
        async with self.lock:
            self.inflight[key_id] = max(0, self.inflight.get(key_id, 1) - 1)


class FirstToken:
    """Finds the moment a reply starts carrying generated output.

    The first bytes of an SSE stream say nothing about the prefill: engines
    open the stream at once with an empty role delta (or message_start) and
    send keep-alive comments while they still read the prompt. TTFT is taken
    from the first event with text, reasoning or a tool call in it.

    feed() returns True from the chunk that completes that event onwards. Only
    the unfinished last line is kept, so nothing is buffered on the way."""

    def __init__(self):
        self.tail = b""
        self.seen = False

    def feed(self, chunk: bytes) -> bool:
        if self.seen:
            return True
        *lines, self.tail = (self.tail + chunk).split(b"\n")
        self.seen = any(self._has_output(line) for line in lines)
        if self.seen:
            self.tail = b""
        return self.seen

    @staticmethod
    def _has_output(line: bytes) -> bool:
        if not line.startswith(b"data:"):
            return False
        try:
            ev = json.loads(line[5:])
        except ValueError:  # [DONE], or not JSON
            return False
        if not isinstance(ev, dict):
            return False
        kind = ev.get("type")
        if isinstance(kind, str):
            # Messages API. A tool call counts from its opening block, which
            # carries the name the model wrote.
            if kind == "content_block_start":
                block = ev.get("content_block")
                return isinstance(block, dict) and (
                    str(block.get("type", "")).endswith("tool_use")
                    or bool(block.get("text") or block.get("thinking")))
            if kind == "content_block_delta":
                delta = ev.get("delta")
                return isinstance(delta, dict) and any(
                    delta.get(k) for k in ("text", "thinking", "partial_json"))
            # Responses API and transcriptions: response.output_text.delta...
            return kind.endswith(".delta") and bool(ev.get("delta"))
        # Chat completions, and `text` for plain completions.
        for choice in ev.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if choice.get("text") or (isinstance(delta, dict) and any(
                    delta.get(k) for k in ("content", "reasoning_content",
                                           "reasoning", "tool_calls",
                                           "function_call", "refusal"))):
                return True
        return False


class Gateway:
    def __init__(self, conn, blobs, cfg):
        self.conn = conn
        self.blobs = blobs
        self.cfg = cfg
        self.limits = Limits()
        self.client = httpx.AsyncClient(
            # read=None is deliberate: a cold prefill of a prompt of a few
            # hundred thousand tokens can take minutes before the first byte.
            # A read timeout would cut exactly the longest requests.
            timeout=httpx.Timeout(connect=10.0, read=None, write=120.0, pool=10.0),
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
            follow_redirects=False,
        )
        self.aliases = tuple(cfg.get("model_aliases") or ())
        self._served: tuple[float, str | None] = (0.0, None)
        self._served_lock = asyncio.Lock()

    def upstream_auth(self, base: str) -> dict:
        """Auth header for the upstream at this base URL; empty when no key
        is configured for it. Looked up by URL, so /v1/messages falling back
        to the engine uses the engine's key."""
        for name in ("engine", "agentic", "stt", "tts"):
            token = self.cfg.get(f"{name}_api_key")
            if token and self.cfg.get(f"{name}_base") == base:
                return {"authorization": f"Bearer {token}"}
        return {}

    # ------------------------------------------------------------- aliases

    async def _engine_models(self) -> tuple[int, dict | None, bytes]:
        """The engine's own /v1/models: status, parsed body (None if not
        JSON) and raw bytes."""
        base = self.cfg["engine_base"]
        r = await self.client.get(base.rstrip("/") + "/v1/models",
                                  headers=self.upstream_auth(base), timeout=10.0)
        try:
            data = r.json()
        except ValueError:
            data = None
        return r.status_code, data if isinstance(data, dict) else None, r.content

    @staticmethod
    def _first_model_id(data: dict | None) -> str | None:
        for item in (data or {}).get("data") or []:
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                return item["id"]
        return None

    async def served_model(self, refresh: bool = False) -> str | None:
        """The name the engine serves now, cached for SERVED_TTL_S. None when
        the engine cannot be asked; the caller then forwards the alias as
        sent and the engine answers as it would."""
        ts, name = self._served
        if not refresh and name and time.monotonic() - ts < SERVED_TTL_S:
            return name
        async with self._served_lock:
            ts, name = self._served
            if not refresh and name and time.monotonic() - ts < SERVED_TTL_S:
                return name
            try:
                status, data, _ = await self._engine_models()
            except Exception:
                return name  # engine down: keep the last name we knew
            name = self._first_model_id(data) if status == 200 else None
            self._served = (time.monotonic(), name)
            return name

    def forget_served(self) -> None:
        self._served = (0.0, None)

    def with_aliases(self, data: dict) -> dict:
        """/v1/models with every alias appended after the real entries, each a
        copy of the first model's entry under the alias's id. Both the
        OpenAI `data` list and llama.cpp's `models` list get them."""
        out = dict(data)
        for list_key in ("data", "models"):
            items = out.get(list_key)
            if not isinstance(items, list) or not items or not isinstance(items[0], dict):
                continue
            first = items[0]
            # The name field differs between engines: `id` (OpenAI, vLLM, SGLang),
            # `model` and `name` (llama.cpp). Every one present is renamed.
            id_keys = [k for k in ("id", "model", "name") if isinstance(first.get(k), str)]
            if not id_keys:
                continue
            seen = {i.get(id_keys[0]) for i in items if isinstance(i, dict)}
            extra = []
            for alias in self.aliases:
                if alias in seen:
                    continue
                e = dict(first)
                for k in id_keys:
                    e[k] = alias
                extra.append(e)
            out[list_key] = items + extra
        return out

    # ---------------------------------------------------------------- auth

    def client_ip(self, request: HTTPConnection) -> str:
        """Only believe X-Forwarded-For from a trusted proxy. Otherwise any
        client can claim any address and every IP-based decision is fiction."""
        peer = request.client.host if request.client else "?"
        xff = request.headers.get("x-forwarded-for")
        if xff and self._trusted(peer):
            return xff.split(",")[0].strip()
        return peer

    def _trusted(self, ip: str) -> bool:
        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            return False
        return any(addr in net for net in self.cfg["trusted_proxies"])

    def lookup(self, presented: str):
        h = sha256_hex(presented)
        row = self.conn.execute(
            "SELECT k.*, u.name AS user_name, u.disabled AS user_disabled"
            " FROM keys k JOIN users u ON u.id=k.user_id WHERE k.key_hash=?",
            (h,),
        ).fetchone()
        if row is None:
            return None, "unknown_key"
        if not hmac.compare_digest(row["key_hash"], h):
            return None, "unknown_key"
        if row["revoked_at"]:
            return None, "revoked"
        if row["expires_at"] and row["expires_at"] < time.time():
            return None, "expired"
        if row["user_disabled"]:
            return None, "user_disabled"
        return row, None

    def day_usage(self, key_id: int) -> tuple[int, int]:
        row = self.conn.execute(
            "SELECT COALESCE(SUM(input_tokens),0) i, COALESCE(SUM(output_tokens),0) o"
            " FROM requests WHERE key_id=? AND ts>?",
            (key_id, time.time() - 86400),
        ).fetchone()
        return row["i"], row["o"]

    def rpm(self, key_id: int) -> int:
        # Speech requests are left out: a client that voices a reply sends one
        # per sentence, often ten or more at once, which would eat the budget
        # meant for model calls. The TTS service is expected to queue them.
        #
        # Requests this proxy refused itself (denied IS NOT NULL) are left out
        # too: they never reached the model, and counting them made the window
        # renew itself, so a client retrying its 429s stayed locked out for as
        # long as it kept retrying.
        return self.conn.execute(
            "SELECT COUNT(*) c FROM requests" + self._RPM_WHERE,
            (key_id, time.time() - 60, *UNLIMITED_PATHS, safeguards.CLASSIFIER_PATH),
        ).fetchone()["c"]

    _RPM_WHERE = (
        " WHERE key_id=? AND ts>? AND denied IS NULL"
        f" AND path NOT IN ({','.join('?' * (len(UNLIMITED_PATHS) + 1))})"
    )

    def rpm_retry_after(self, key_id: int, limit: int) -> int:
        # Seconds until the window holds fewer than `limit` counted requests:
        # that is when the limit-th newest one ages past 60 s.
        row = self.conn.execute(
            "SELECT ts FROM requests" + self._RPM_WHERE
            + " ORDER BY ts DESC LIMIT 1 OFFSET ?",
            (key_id, time.time() - 60, *UNLIMITED_PATHS,
             safeguards.CLASSIFIER_PATH, limit - 1),
        ).fetchone()
        if row is None:
            return 1
        return max(1, math.ceil(row["ts"] + 60 - time.time()))

    # --------------------------------------------------------------- record

    def record(self, **kw) -> int:
        cols = ",".join(kw)
        marks = ",".join("?" * len(kw))
        return self.conn.execute(
            f"INSERT INTO requests({cols}) VALUES({marks})", tuple(kw.values())
        ).lastrowid

    def deny(self, request: Request, reason: str, status: int, msg: str,
             key_id=None, user_id=None, model=None,
             retry_after: int | None = None, path: str | None = None) -> Response:
        self.record(
            ts=time.time(), key_id=key_id, user_id=user_id,
            client_ip=self.client_ip(request),
            session_id=request.headers.get("x-claude-code-session-id"),
            method=request.method, path=path or request.url.path, model=model,
            status=status, denied=reason,
        )
        kind = "authentication_error" if status == 401 else "invalid_request_error"
        hdrs = {"www-authenticate": "Bearer"} if status == 401 else {}
        if retry_after is not None:
            hdrs["retry-after"] = str(retry_after)
        return JSONResponse(
            {"type": "error", "error": {"type": kind, "message": msg}},
            status_code=status, headers=hdrs or None,
        )

    # ------------------------------------------------------------- realtime

    @staticmethod
    def _rt_format(text: str, cur: tuple[str, int]) -> tuple[str, int]:
        """Input audio format named in a session update, either dialect, as
        (pcm16|ulaw|alaw, rate). Anything unreadable keeps the current one."""
        try:
            s = json.loads(text).get("session") or {}
        except (ValueError, AttributeError):
            return cur
        f = ((s.get("audio") or {}).get("input") or {}).get("format")
        if isinstance(f, dict):
            t = f.get("type") or ""
            if t == "audio/pcmu":
                return ("ulaw", 8000)
            if t == "audio/pcma":
                return ("alaw", 8000)
            if t == "audio/pcm":
                return ("pcm16", int(f.get("rate") or 24000))
        f = s.get("input_audio_format")
        if isinstance(f, str):
            return {"g711_ulaw": ("ulaw", 8000), "g711_alaw": ("alaw", 8000)}.get(
                f, ("pcm16", 24000))
        return cur

    def _rt_capture(self, req_id, audio: bytearray, fmt, updates) -> str | None:
        """Store a realtime session's audio as a WAV block plus a skeleton
        holding the session updates, mirroring what an upload capture leaves."""
        blocks, files = [], []
        if audio:
            h = self.blobs.put(store_mod.realtime_wav(bytes(audio), *fmt), "audio/wav")
            files.append({"field": "input_audio_buffer", "filename": "session.wav",
                          "content_type": "audio/wav", "$blob": h})
            blocks.append(h)
        skel = {"realtime": {"format": fmt[0], "rate": fmt[1],
                             "truncated": len(audio) >= REALTIME_CAPTURE_MAX},
                "session_updates": updates, "files": files}
        store_mod.record_blocks(self.conn, req_id,
                                [("messages", "user", "input_audio", h, h) for h in blocks])
        return self.blobs.put(store_mod._canon(skel))

    @staticmethod
    async def _rt_error(ws: WebSocket, code: str, message: str, kind="invalid_request_error"):
        await ws.send_text(json.dumps({
            "event_id": "event_" + secrets.token_hex(10), "type": "error",
            "error": {"type": kind, "code": code, "message": message,
                      "param": None, "event_id": None}}))

    async def handle_realtime(self, ws: WebSocket) -> None:
        """Authenticated relay for /v1/realtime. Same keys, limits and log as
        the HTTP path; a session holds one concurrency slot while open.
        Frames are forwarded untouched."""
        t_start = time.perf_counter()
        offered = ws.scope.get("subprotocols") or []
        auth = ws.headers.get("authorization", "")
        presented = ws.headers.get("x-api-key") or (
            auth[7:] if auth.lower().startswith("bearer ") else "")
        for p in offered:
            if p.startswith(KEY_SUBPROTOCOL):
                presented = presented or p[len(KEY_SUBPROTOCOL):]
        sub = "realtime" if "realtime" in offered else None
        path = ws.url.path
        model = ws.query_params.get("model") or self.cfg.get("stt_default_model")

        def log_row(**kw) -> int:
            return self.record(ts=time.time(), client_ip=self.client_ip(ws),
                               method="WS", path=path, model=model, **kw)

        async def refuse(reason, code, msg, close_code, key=None):
            log_row(key_id=key and key["id"], user_id=key and key["user_id"],
                    status=close_code, denied=reason)
            await ws.accept(subprotocol=sub)
            await self._rt_error(ws, code, msg)
            await ws.close(close_code)

        if not presented:
            return await refuse("no_key", "invalid_api_key", "Missing API key.", 1008)
        key, why = self.lookup(presented)
        if key is None:
            return await refuse(why, "invalid_api_key", f"API key rejected: {why}.", 1008)
        if not self.cfg.get("stt_base"):
            return await refuse("path_not_allowed", "not_found",
                                "Realtime transcription is not configured.", 1008, key)
        if key["max_rpm"] and self.rpm(key["id"]) >= key["max_rpm"]:
            return await refuse("rate_limited", "rate_limit_exceeded",
                                "Per-minute request limit reached.", 1013, key)
        if not await self.limits.acquire(key["id"], key["max_concurrency"]):
            return await refuse("concurrency", "rate_limit_exceeded",
                                "Too many concurrent requests for this key.", 1013, key)
        try:
            await self._relay_realtime(ws, key, offered, sub, t_start, log_row)
        finally:
            await self.limits.release(key["id"])

    async def _relay_realtime(self, ws, key, offered, sub, t_start, log_row):
        base = self.cfg["stt_base"]
        url = base.replace("https://", "wss://", 1).replace("http://", "ws://", 1)
        url = url.rstrip("/") + ws.url.path + (f"?{ws.url.query}" if ws.url.query else "")
        headers = self.upstream_auth(base)
        if ("openai-beta.realtime-v1" in offered
                or "realtime=v1" in ws.headers.get("openai-beta", "")):
            headers["OpenAI-Beta"] = "realtime=v1"
        req_id = log_row(key_id=key["id"], user_id=key["user_id"], upstream=base,
                         streamed=1)
        self.conn.execute("UPDATE keys SET last_used=? WHERE id=?", (time.time(), key["id"]))
        try:
            upstream = await ws_connect(url, additional_headers=headers,
                                        subprotocols=["realtime"] if sub else None,
                                        open_timeout=10, max_size=2**24)
        except Exception as exc:
            self.conn.execute("UPDATE requests SET status=?,error=?,total_ms=? WHERE id=?",
                              (502, repr(exc), int((time.perf_counter() - t_start) * 1000), req_id))
            await ws.accept(subprotocol=sub)
            await self._rt_error(ws, "upstream_unreachable", f"Upstream unreachable: {exc}",
                                 "server_error")
            await ws.close(1011)
            return

        await ws.accept(subprotocol=sub)
        transcripts: list[str] = []
        stats = {"seconds": 0.0, "first": None, "close": None}
        capture = bool(key["capture_bodies"])
        audio = bytearray()
        # OpenAI's default for both dialects until a session update says otherwise.
        fmt = [("pcm16", 24000)]
        updates: list = []

        async def client_to_upstream():
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    stats["close"] = stats["close"] or f"client:{msg.get('code')}"
                    return
                text = msg.get("text")
                if text is not None and capture:
                    head = text[:256]
                    if ('"input_audio_buffer.append"' in head
                            and len(audio) < REALTIME_CAPTURE_MAX):
                        try:
                            audio.extend(base64.b64decode(json.loads(text).get("audio") or ""))
                            del audio[REALTIME_CAPTURE_MAX:]
                        except (ValueError, binascii.Error, AttributeError):
                            pass
                    elif any(s in text[:4096] for s in SESSION_UPDATES):
                        fmt[0] = self._rt_format(text, fmt[0])
                        try:
                            updates.append(json.loads(text))
                        except ValueError:
                            pass
                if text is not None:
                    await upstream.send(text)
                elif msg.get("bytes") is not None:
                    await upstream.send(msg["bytes"])

        async def upstream_to_client():
            try:
                async for msg in upstream:
                    if isinstance(msg, str):
                        if "input_audio_transcription.completed" in msg[:256]:
                            try:
                                ev = json.loads(msg)
                                transcripts.append(ev.get("transcript") or "")
                                stats["seconds"] += float((ev.get("usage") or {}).get("seconds") or 0)
                                if stats["first"] is None:
                                    stats["first"] = int((time.perf_counter() - t_start) * 1000)
                            except ValueError:
                                pass
                        await ws.send_text(msg)
                    else:
                        await ws.send_bytes(msg)
            except ConnectionClosed:
                pass
            stats["close"] = stats["close"] or f"upstream:{upstream.close_code}"

        tasks = [asyncio.create_task(client_to_upstream()),
                 asyncio.create_task(upstream_to_client())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in tasks:
                t.cancel()
            # Record before any await: closing a socket whose peer already
            # vanished can raise, or this task can itself be cancelled, and
            # neither may cost the log row.
            payload = "\n".join(transcripts).encode()
            h = (self.blobs.put(payload, "text/plain")
                 if capture and payload else None)
            skel_h = None
            if capture:
                try:
                    skel_h = self._rt_capture(req_id, audio, fmt[0], updates)
                except Exception:  # logging must never break serving
                    skel_h = None
            # Audio seconds have no token column; stop_reason carries them
            # together with who closed the session.
            self.conn.execute(
                "UPDATE requests SET status=?,ttft_ms=?,total_ms=?,stop_reason=?,"
                "response_hash=?,skeleton_hash=? WHERE id=?",
                (101, stats["first"], int((time.perf_counter() - t_start) * 1000),
                 f"{stats['close']} turns={len(transcripts)} audio={stats['seconds']:.1f}s",
                 h, skel_h, req_id))
            await asyncio.gather(*tasks, return_exceptions=True)
            for closer in (upstream.close, ws.close):
                try:
                    if closer is ws.close and ws.application_state != WebSocketState.CONNECTED:
                        continue
                    await closer()
                except Exception:
                    pass

    # ---------------------------------------------------------------- proxy

    def route_for(self, path: str, method: str = "GET") -> str | None:
        """Upstream for an already cleaned path (see clean_path), or None.
        Default deny: unknown paths, and those whose upstream is not
        configured, are not forwarded."""
        if _under(path, AGENTIC_PREFIXES):
            return self.cfg.get("agentic_base") or self.cfg["engine_base"]
        if path in STT_PATHS:
            return self.cfg.get("stt_base") or None
        if path in TTS_PATHS or (path == TTS_VOICES_PATH and method == "GET"):
            return self.cfg.get("tts_base") or None
        if _under(path, ENGINE_PREFIXES):
            return self.cfg["engine_base"]
        return None

    async def handle(self, request: Request) -> Response:
        t_start = time.perf_counter()

        auth = request.headers.get("authorization", "")
        presented = request.headers.get("x-api-key") or (
            auth[7:] if auth.lower().startswith("bearer ") else "")
        if not presented:
            return self.deny(request, "no_key", 401, "Missing API key.")

        key, why = self.lookup(presented)
        if key is None:
            return self.deny(request, why, 401, f"API key rejected: {why}.")

        # Every decision below, and the upstream URL, use the cleaned path.
        path = clean_path(request.url.path)
        upstream = self.route_for(path, request.method) if path is not None else None
        if upstream is None:
            return self.deny(request, "path_not_allowed", 404,
                             f"This proxy does not forward {request.url.path}.",
                             key["id"], key["user_id"])

        raw = await request.body()
        if len(raw) > self.cfg["max_body"]:
            return self.deny(request, "body_too_large", 413,
                             "Request body exceeds the configured limit.",
                             key["id"], key["user_id"], path=path)

        body = None
        if raw.lstrip()[:1] in (b"{", b"["):
            try:
                body = json.loads(raw)
            except ValueError:
                body = None

        model = body.get("model") if isinstance(body, dict) else None
        streamed = bool(isinstance(body, dict) and body.get("stream"))
        is_form = path in STT_PATHS
        if is_form:
            ctype = request.headers.get("content-type", "")
            model = multipart_field(raw, ctype, "model")
            streamed = (multipart_field(raw, ctype, "stream") or "").lower() == "true"
        # OpenAI clients send no session header. `user` identifies who, not
        # which conversation, so it is prefixed to keep the two apart in the
        # UI rather than passed off as a session id. Kept as a local: the
        # Gateway instance is shared across concurrent requests.
        client_user = None
        if isinstance(body, dict) and body.get("user"):
            client_user = "user:" + str(body["user"])[:48]

        # See this module's docstring: stream_options injection, off unless
        # INJECT_STREAM_USAGE says otherwise, never on /v1/messages nor over
        # an explicit client setting.
        # The exceptions to "never modified" (module docstring) all edit one
        # copy, re-serialised once; the logged body keeps what the client sent.
        patched = dict(body) if isinstance(body, dict) else None
        changed = False
        if (self.cfg["inject_stream_usage"] and streamed
                and patched is not None
                and "stream_options" not in patched
                and path in OPENAI_STREAM_PATHS):
            patched["stream_options"] = {"include_usage": True}
            changed = True

        # Workaround, see THINKING_DISPLAY_OK. Only the unknown value is
        # dropped.
        thinking = patched.get("thinking") if patched is not None else None
        if (_under(path, ("/v1/messages",))
                and isinstance(thinking, dict)
                and "display" in thinking
                and thinking["display"] not in THINKING_DISPLAY_OK):
            patched["thinking"] = {k: v for k, v in thinking.items()
                                   if k != "display"}
            changed = True

        # Model alias, see MODEL_ALIASES. From here on `model` is the name the
        # engine serves: the log, the classifier and the engine all see it.
        if (patched is not None and isinstance(model, str) and model in self.aliases
                and upstream in (self.cfg["engine_base"], self.cfg.get("agentic_base"))):
            served = await self.served_model()
            if served and served != model:
                patched["model"] = served
                model = served
                changed = True
        raw_upstream = (json.dumps(patched, separators=(",", ":")).encode()
                        if changed else raw)

        if (request.method == "GET" and path == "/v1/models"
                and self.aliases):
            return await self._models_with_aliases(request, key, t_start)

        # Speech and token counting are exempt from the per-minute and
        # concurrency limits (see rpm() and UNLIMITED_PATHS): those protect
        # generation, and the TTS service queues its own work.
        unlimited = path in UNLIMITED_PATHS
        if key["max_rpm"] and not unlimited and self.rpm(key["id"]) >= key["max_rpm"]:
            wait = self.rpm_retry_after(key["id"], key["max_rpm"])
            return self.deny(request, "rate_limited", 429,
                             f"Per-minute request limit reached; retry in {wait} s.",
                             key["id"], key["user_id"], model, retry_after=wait,
                             path=path)

        if key["max_input_tokens_day"] or key["max_output_tokens_day"]:
            used_in, used_out = self.day_usage(key["id"])
            if key["max_input_tokens_day"] and used_in >= key["max_input_tokens_day"]:
                return self.deny(request, "input_budget", 429,
                                 "Daily input token budget exhausted.",
                                 key["id"], key["user_id"], model, path=path)
            if key["max_output_tokens_day"] and used_out >= key["max_output_tokens_day"]:
                return self.deny(request, "output_budget", 429,
                                 "Daily output token budget exhausted.",
                                 key["id"], key["user_id"], model, path=path)

        if unlimited:
            return await self._forward(request, path, raw_upstream, body, key,
                                       upstream, model, streamed, t_start,
                                       client_user)
        if not await self.limits.acquire(key["id"], key["max_concurrency"]):
            return self.deny(request, "concurrency", 429,
                             "Too many concurrent requests for this key.",
                             key["id"], key["user_id"], model, path=path)
        # The slot is held until the response body has been fully sent, not
        # until _forward returns: for a streamed reply that is the moment the
        # upstream headers arrive, which used to let a key with a limit of 2
        # run any number of generations at once.
        released = False

        async def release_once():
            nonlocal released
            if not released:
                released = True
                await self.limits.release(key["id"])

        try:
            resp = await self._forward(request, path, raw_upstream, body, key,
                                       upstream, model, streamed, t_start,
                                       client_user)
        except BaseException:
            await release_once()
            raise
        if not isinstance(resp, StreamingResponse):
            await release_once()
            return resp
        inner = resp.body_iterator

        async def holding_slot():
            try:
                async for chunk in inner:
                    yield chunk
            finally:
                await release_once()

        resp.body_iterator = holding_slot()
        # Also after the response, in case the body was never iterated (the
        # client left before it started): a generator that never ran has no
        # finally to run. release_once makes the two paths safe together.
        resp.background = BackgroundTask(release_once)
        return resp

    async def _forward(self, request, path, raw, body, key, upstream, model,
                       streamed, t_start, client_user=None):
        # Capture before forwarding, so a request that fails upstream is on
        # record with its body.
        skeleton_hash, blocks = None, []
        is_form = path in STT_PATHS
        if (body is not None or (is_form and raw)) and key["capture_bodies"]:
            try:
                if is_form:
                    # Audio upload: the file is kept with its media type so
                    # the UI can play it; the text fields are the skeleton.
                    skel, blocks = store_mod.split_form(
                        raw, request.headers.get("content-type", ""), self.blobs)
                else:
                    skel, blocks = store_mod.split_request(body, self.blobs)
                skeleton_hash = self.blobs.put(store_mod._canon(skel))
            except Exception as exc:  # logging must never break serving
                skeleton_hash = self.blobs.put(
                    store_mod._canon({"capture_error": repr(exc)}))

        req_id = self.record(
            ts=time.time(), key_id=key["id"], user_id=key["user_id"],
            client_ip=self.client_ip(request),
            session_id=(request.headers.get("x-claude-code-session-id")
                        or client_user),
            method=request.method, path=path, upstream=upstream,
            model=model, streamed=int(streamed), skeleton_hash=skeleton_hash,
        )
        store_mod.record_blocks(self.conn, req_id, blocks)
        self.conn.execute("UPDATE keys SET last_used=? WHERE id=?",
                          (time.time(), key["id"]))

        headers = {k: v for k, v in request.headers.items()
                   if k.lower() not in DROP_REQ}
        headers.update(self.upstream_auth(upstream))
        url = upstream.rstrip("/") + path
        if request.url.query:
            url += "?" + request.url.query

        req = self.client.build_request(
            request.method, url, headers=headers,
            content=raw or None,  # verbatim: the client's own bytes
        )
        try:
            resp = await self.client.send(req, stream=True)
        except Exception as exc:
            self.conn.execute(
                "UPDATE requests SET status=?,error=?,total_ms=? WHERE id=?",
                (502, repr(exc), int((time.perf_counter() - t_start) * 1000),
                 req_id))
            return JSONResponse(
                {"type": "error",
                 "error": {"type": "api_error",
                           "message": f"Upstream unreachable: {exc}"}},
                status_code=502)

        out_headers = {k: v for k, v in resp.headers.items()
                       if k.lower() not in DROP_RESP}
        if resp.status_code == 404 and model:
            # Maybe the engine now serves another model: ask again next time.
            self.forget_served()

        # Claude Code auto mode: the reply must carry verdicts on its tool
        # calls (safeguards.py). Only a 200 from /v1/messages is stamped.
        evaluator = None
        entry = (safeguards.requested(body.get("safeguards"))
                 if isinstance(body, dict) else None)
        if (entry is not None and self.cfg["safeguards_classifier"]
                and path == "/v1/messages"
                and resp.status_code == 200 and model):
            log_ctx = (key, request.headers.get("x-claude-code-session-id") or client_user,
                       self.client_ip(request), req_id)
            evaluator = safeguards.Evaluator(
                model=model, request=body, entry=entry,
                post=self._classifier_post,
                log=lambda b, s, p, t0, e: self._classifier_log(log_ctx, b, s, p, t0, e),
                timeout=self.cfg["safeguards_timeout"])
        is_sse = "text/event-stream" in resp.headers.get("content-type", "")
        stamper = safeguards.StreamStamper(evaluator) if evaluator and is_sse else None
        held: list[bytes] | None = [] if evaluator and not is_sse else None

        async def shaped(chunk: bytes) -> list[bytes]:
            if stamper is not None:
                return await stamper.feed(chunk)
            if held is not None:
                held.append(chunk)
                return []
            return [chunk]

        async def shaped_end() -> list[bytes]:
            if stamper is not None:
                return await stamper.flush()
            if held is not None:
                return [await safeguards.stamp_message(b"".join(held), evaluator)]
            return []

        async def body_iter():
            chunks: list[bytes] = []
            total, ttft = 0, None
            broken = None
            # Only a text stream has a first token to look for. Audio, JSON
            # and errors are timed by their first bytes.
            first = (FirstToken() if is_sse and resp.status_code == 200
                     and path not in TTS_PATHS else None)

            def keep(out: bytes) -> bytes:
                nonlocal total
                total += len(out)
                if total <= self.cfg["max_capture"]:
                    chunks.append(out)
                return out

            try:
                async for chunk in resp.aiter_raw():
                    if ttft is None and chunk and (first is None or first.feed(chunk)):
                        ttft = int((time.perf_counter() - t_start) * 1000)
                    for out in await shaped(chunk):
                        yield keep(out)
                for out in await shaped_end():
                    yield keep(out)
            except Exception as exc:
                # The upstream died mid-body: the status line already went out
                # as 200, so the log is the only place this failure shows up.
                broken = f"upstream stream broken: {exc!r}"
                raise
            finally:
                await resp.aclose()
                speech = None
                if path in TTS_PATHS and isinstance(body, dict):
                    speech = {"chars": len(str(body.get("input") or "")),
                              "fmt": str(body.get("response_format") or "mp3"),
                              "sse": body.get("stream_format") == "sse"}
                self._finish(req_id, resp.status_code, b"".join(chunks),
                             ttft, t_start, key["capture_bodies"], speech)
                if broken:
                    self.conn.execute("UPDATE requests SET error=? WHERE id=?",
                                      (broken[:500], req_id))

        return StreamingResponse(
            body_iter(), status_code=resp.status_code, headers=out_headers,
            media_type=resp.headers.get("content-type"),
        )

    async def _models_with_aliases(self, request, key, t_start) -> Response:
        """GET /v1/models: the engine's list, then the aliases (see
        MODEL_ALIASES). Logged like any forwarded request. If the engine's
        answer is not a model list it is passed on as it came."""
        req_id = self.record(
            ts=time.time(), key_id=key["id"], user_id=key["user_id"],
            client_ip=self.client_ip(request), session_id=None,
            method=request.method, path=request.url.path,
            upstream=self.cfg["engine_base"], model=None, streamed=0,
            skeleton_hash=None)
        try:
            status, data, content = await self._engine_models()
        except Exception as exc:
            self.conn.execute(
                "UPDATE requests SET status=?,error=?,total_ms=? WHERE id=?",
                (502, repr(exc), int((time.perf_counter() - t_start) * 1000), req_id))
            return JSONResponse(
                {"type": "error", "error": {"type": "api_error",
                                            "message": f"Upstream unreachable: {exc}"}},
                status_code=502)
        if status == 200 and data is not None:
            served = self._first_model_id(data)
            self._served = (time.monotonic(), served)
            content = json.dumps(self.with_aliases(data), separators=(",", ":")).encode()
        self._finish(req_id, status, content, None, t_start, key["capture_bodies"])
        return Response(content, status_code=status, media_type="application/json")

    async def _classifier_post(self, body: dict) -> tuple[int, bytes]:
        """Auto mode classifier call, straight to the engine: it is the
        gateway's own request, so it skips the messages upstream and the key limits."""
        base = self.cfg["engine_base"]
        r = await self.client.post(base.rstrip("/") + "/v1/chat/completions",
                                   headers=self.upstream_auth(base), json=body)
        return r.status_code, r.content

    def _classifier_log(self, ctx, body, status, payload, t0, error):
        """Own row for each classifier call, on the caller's key, so its
        tokens count and what it flagged can be read back."""
        key, session, ip, parent_id = ctx
        try:
            skeleton_hash, blocks = None, []
            if key["capture_bodies"]:
                skel, blocks = store_mod.split_request(body, self.blobs)
                skeleton_hash = self.blobs.put(store_mod._canon(skel))
            req_id = self.record(
                ts=time.time(), key_id=key["id"], user_id=key["user_id"],
                client_ip=ip, session_id=session, method="POST",
                path=safeguards.CLASSIFIER_PATH, upstream=self.cfg["engine_base"],
                model=body.get("model"), streamed=0, skeleton_hash=skeleton_hash,
            )
            store_mod.record_blocks(self.conn, req_id, blocks)
            code = status if status is not None else (504 if error == "timeout" else 502)
            self._finish(req_id, code, payload or b"", None, t0, key["capture_bodies"])
            note = f"for request {parent_id}" + (f"; {error}" if error else "")
            self.conn.execute("UPDATE requests SET error=? WHERE id=?",
                              (note[:500], req_id))
        except Exception as exc:  # logging must never break serving
            print(f"safeguards log failed: {exc!r}", flush=True)

    def _finish(self, req_id, status, payload, ttft, t_start, capture, speech=None):
        if speech and status == 200:
            return self._finish_speech(req_id, status, payload, ttft, t_start, capture, speech)
        usage, stop = self._usage_from(payload)
        h = self.blobs.put(payload, "text/plain") if (capture and payload) else None
        self.conn.execute(
            "UPDATE requests SET status=?,ttft_ms=?,total_ms=?,stop_reason=?,"
            "input_tokens=?,output_tokens=?,cache_read_tokens=?,"
            "cache_write_tokens=?,response_hash=? WHERE id=?",
            (status, ttft, int((time.perf_counter() - t_start) * 1000), stop,
             usage.get("input_tokens"), usage.get("output_tokens"),
             usage.get("cache_read_input_tokens"),
             usage.get("cache_creation_input_tokens"), h, req_id),
        )

    def _finish_speech(self, req_id, status, payload, ttft, t_start, capture, speech):
        """TTS: keep the audio itself, playable in the UI. An SSE reply is
        reassembled from its base64 deltas; raw pcm (24 kHz s16le, OpenAI's
        definition) is wrapped in a WAV header so a browser can play it."""
        audio, seconds = payload, None
        if speech["sse"]:
            parts = []
            for line in payload.decode("utf-8", "replace").splitlines():
                if not line.startswith("data:"):
                    continue
                try:
                    ev = json.loads(line[5:])
                except ValueError:
                    continue
                if ev.get("type") == "speech.audio.delta":
                    try:
                        parts.append(base64.b64decode(ev.get("audio") or ""))
                    except (binascii.Error, ValueError):
                        pass
                elif ev.get("type") == "speech.audio.done" and ev.get("seconds") is not None:
                    seconds = float(ev["seconds"])
            audio = b"".join(parts)
        media = SPEECH_MEDIA.get(speech["fmt"], "application/octet-stream")
        if speech["fmt"] == "pcm":
            seconds = seconds or len(audio) / 48000
            audio, media = store_mod.pcm16_wav(audio[: len(audio) & ~1], 24000), "audio/wav"
        stop = f"chars={speech['chars']}" + (f" audio={seconds:.1f}s" if seconds else "")
        h = self.blobs.put(audio, media) if (capture and audio) else None
        self.conn.execute(
            "UPDATE requests SET status=?,ttft_ms=?,total_ms=?,stop_reason=?,response_hash=?"
            " WHERE id=?",
            (status, ttft, int((time.perf_counter() - t_start) * 1000), stop, h, req_id))

    @staticmethod
    def _usage_from(payload: bytes):
        """Pull usage from either a JSON body or an SSE stream. The cached
        counters arrive on message_start and the output count on
        message_delta, so both are merged rather than replaced."""
        usage: dict = {}
        stop = None
        if not payload:
            return usage, stop
        text = payload.decode("utf-8", "replace")
        if text.lstrip().startswith("{"):
            try:
                obj = json.loads(text)
                stop = obj.get("stop_reason")
                if not stop:
                    for ch in obj.get("choices") or []:
                        if isinstance(ch, dict) and ch.get("finish_reason"):
                            stop = ch["finish_reason"]
                            break
                return Gateway._normalise_usage(obj.get("usage") or {}), stop
            except ValueError:
                return usage, stop
        for line in text.splitlines():
            if not line.startswith("data:"):
                continue
            try:
                ev = json.loads(line[5:].strip())
            except ValueError:
                continue
            if isinstance(ev.get("message"), dict):
                usage.update(ev["message"].get("usage") or {})
                stop = ev["message"].get("stop_reason") or stop
            if isinstance(ev.get("usage"), dict):
                usage.update({k: v for k, v in ev["usage"].items()
                              if v is not None})
            # Responses API: usage rides inside response.completed.
            if isinstance(ev.get("response"), dict):
                ru = ev["response"].get("usage")
                if isinstance(ru, dict):
                    usage.update({k: v for k, v in ru.items() if v is not None})
                if ev["response"].get("status"):
                    stop = ev["response"].get("status") or stop
            if isinstance(ev.get("delta"), dict) and ev["delta"].get("stop_reason"):
                stop = ev["delta"]["stop_reason"]
            # OpenAI streams carry usage only in the final chunk, and only
            # when the client asked for it with stream_options.include_usage.
            for ch in ev.get("choices") or []:
                if isinstance(ch, dict) and ch.get("finish_reason"):
                    stop = ch["finish_reason"]
        return Gateway._normalise_usage(usage), stop

    @staticmethod
    def _normalise_usage(u: dict) -> dict:
        """Map OpenAI field names onto the Anthropic ones this schema stores,
        so one set of columns covers both transports."""
        if not u:
            return u
        if "input_tokens" in u and "input_tokens_details" not in u:
            return u
        out = dict(u)
        if "completion_tokens" in u:
            out["output_tokens"] = u["completion_tokens"]
        cached = None
        for field in ("prompt_tokens_details", "input_tokens_details"):
            det = u.get(field)
            if isinstance(det, dict) and det.get("cached_tokens") is not None:
                cached = det["cached_tokens"]
                out["cache_read_input_tokens"] = cached
        # Responses API uses the Anthropic names but the OpenAI meaning:
        # input_tokens there includes the cached part, so it is corrected to
        # the uncached count this schema stores everywhere else.
        if "input_tokens" in u and cached:
            out["input_tokens"] = max(0, u["input_tokens"] - cached)
        if "prompt_tokens" in u:
            # OpenAI counts the cached part inside prompt_tokens; Anthropic
            # does not count it in input_tokens. Store the Anthropic meaning
            # so one hit-rate formula is correct for both.
            total = u["prompt_tokens"]
            out["input_tokens"] = max(0, total - cached) if cached else total
        return out


def build(conn, blobs, cfg) -> Starlette:
    gw = Gateway(conn, blobs, cfg)

    async def catch_all(request: Request):
        return await gw.handle(request)

    async def realtime(ws: WebSocket):
        await gw.handle_realtime(ws)

    return Starlette(routes=[
        WebSocketRoute(REALTIME_PATH, realtime),
        Route("/{path:path}", catch_all,
              methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]),
    ])
