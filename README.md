# llm-gate

An authenticated, logging reverse proxy for a self-hosted LLM engine.

llm-gate sits between the internet and an OpenAI-compatible engine such as
vLLM, SGLang or llama.cpp. It gives each person their own API key with
limits, records every request, and comes with a management UI. The UI shows
what each client sent, what it consumed and why a conversation stopped
hitting the prefix cache.

It was built for a single-GPU home lab shared by a few people. There, one
careless client can evict everyone else's KV cache, and a prompt that changes
by one byte early on costs a full re-prefill.

## Features

- **Per-key access control.** Keys are stored only as hashes and shown once.
  Each key can have an expiry, a concurrency limit, a requests-per-minute
  limit and daily input and output token budgets. Revocation takes effect on
  the next request.
- **Request bodies forwarded unchanged.** The client's bytes reach the
  engine as they were sent and responses stream through without buffering,
  so prefix caching and SSE behave exactly as they do without the proxy. The
  few exceptions are listed below.
- **Full capture with deduplication.** Requests are split into blocks (each
  tool definition, system block and message) and each block is stored once by
  hash. Images and audio are stored once as files. A long conversation costs
  only what is new in each turn, and any request can be rebuilt byte for byte.
- **Cache diagnostics.** For each session, the viewer shows the first block
  where a turn differs from the previous one, which is where the prefix cache
  broke. Two requests can also be compared directly.
- **Consumption and notional cost.** Usage is normalised across the
  Anthropic, OpenAI Chat and Responses formats. Cached tokens are counted
  separately, and pricing rules per model pattern show what the traffic would
  have cost on a metered API.
- **Model aliases.** Names such as `current` always resolve to whatever the
  engine serves now, so clients need no change when the model changes.
- **Claude Code auto mode.** When a `/v1/messages` request asks for
  `safeguards`, the served model judges the tool calls in the reply and the
  verdicts are attached, as the Anthropic API does (see `safeguards.py`).
- **Speech.** Optional routes to OpenAI-compatible transcription
  (`/v1/audio/transcriptions`, plus the `/v1/realtime` WebSocket) and speech
  synthesis (`/v1/audio/speech`, `/v1/audio/voices`) services. Audio is logged and can be played
  in the UI.
- **Default deny.** Only known API paths are forwarded. Paths are normalised
  before they are checked, so `..` segments cannot reach other endpoints of
  the engine.

## Architecture

```mermaid
flowchart LR
    client([Client]) -- TLS --> proxy[Reverse proxy]
    admin([Admin]) -. private network .-> mgmt

    subgraph gate [llm-gate]
        gw[":3032 gateway<br/>auth, limits, capture"]
        mgmt[":3033 management<br/>UI + JSON API"]
    end

    proxy --> gw
    gw -- "/v1/messages, /v1/responses" --> agentic["AGENTIC_BASE<br/>(optional, else engine)"]
    gw -- "/v1/audio/transcriptions, /v1/realtime" --> stt["STT_BASE<br/>(optional)"]
    gw -- "/v1/audio/speech, /v1/audio/voices" --> tts["TTS_BASE<br/>(optional)"]
    gw -- "everything else allowed" --> engine["ENGINE_BASE<br/>(the engine)"]
```

Both listeners run in one process. Under `DATA_DIR` they keep:

- `gate.db`: users, keys, pricing and the audit log. It is small, and it is
  the file to back up.
- `log.db`: the request log and the captured content, deduplicated by hash.
  It grows with traffic and is pruned from the Maintenance page.
- `blobs/`: captured content over 64 KiB, as files.

Earlier versions kept everything in one `proxy.db`. It is split
automatically on the first start and kept as `proxy.db.migrated`, which can
be deleted once the new files are checked.

Client credentials (`Authorization`, `x-api-key`) are removed before a request
is forwarded. If an upstream requires auth of its own, set its `*_API_KEY` and
the gateway sends that key as a bearer token; otherwise requests to it carry
no auth.

### When a request body is changed

Each of these changes affects only fields that never reach the chat template,
so the rendered prompt, and its cached prefix, stay the same:

- `stream_options.include_usage` is added to streamed OpenAI requests when
  `INJECT_STREAM_USAGE=true`;
- an unknown `thinking.display` value is dropped on `/v1/messages`, because
  some SGLang versions reject it;
- a model alias is replaced with the name the engine serves.

The only time a response is held back is for Claude Code auto mode. The final
`message_delta` frame waits while the classifier runs, and every other frame
is sent as soon as it arrives.

## Quick start

```sh
cp .env.example .env
chmod 600 .env
# set ADMIN_KEY (openssl rand -hex 32) and ENGINE_BASE
mkdir -p data && sudo chown 10001:10001 data   # the container's user
docker compose up -d --build
```

Open `http://<host>:3033/` and enter the admin key. Then create a user,
create a key for them, and give the key to their client:

```sh
curl http://<host>:3032/v1/chat/completions \
  -H "Authorization: Bearer sk-gate-..." \
  -H "Content-Type: application/json" \
  -d '{"model": "current", "messages": [{"role": "user", "content": "Hi"}]}'
```

Clients that use the Anthropic API (Claude Code, for example) can send the key
as `x-api-key`. Point them at `http://<host>:3032` as their base URL.

### Deployment notes

- Publish only port 3032, behind a TLS-terminating reverse proxy, and set
  `TRUSTED_PROXIES` to that proxy's address. Otherwise every logged client IP
  is the proxy's.
- Keep port 3033 private. It has its own credential, but it can mint keys and
  read every captured request.
- Make sure the engine and the other upstreams can be reached only from the
  gateway, for example with a firewall rule.
- Captured bodies grow over time. Use the Maintenance page, or
  `POST /api/maintenance/prune`, to delete old requests and any blobs no longer
  referenced. Capture can also be turned off per key.

## Configuration

All settings are environment variables. `.env.example` documents each one.

| Variable | Default | Purpose |
|---|---|---|
| `ADMIN_KEY` | required | Management credential, at least 16 characters |
| `ENGINE_BASE` | `http://localhost:8000` | The engine (`VLLM_BASE` is still read, with a warning) |
| `AGENTIC_BASE` | unset (engine) | Upstream for `/v1/messages`, `/v1/responses`, `/v1/conversations` |
| `STT_BASE`, `TTS_BASE` | unset (disabled) | Speech services |
| `ENGINE_API_KEY`, `AGENTIC_API_KEY`, `STT_API_KEY`, `TTS_API_KEY` | unset (no auth) | Key sent to that upstream as a bearer token |
| `TRUSTED_PROXIES` | `127.0.0.1/32` | CIDRs whose `X-Forwarded-For` is believed |
| `MODEL_ALIASES` | none | Comma-separated aliases for the served model |
| `INJECT_STREAM_USAGE` | `false` | Ask for usage on streamed OpenAI requests |
| `SAFEGUARDS_CLASSIFIER` | `true` | Claude Code auto mode verdicts |
| `MAX_BODY_BYTES` | 128 MiB | Largest request accepted |
| `MAX_CAPTURE_BYTES` | 8 MiB | Most of each response that is kept |
| `DATA_DIR` | `/var/lib/llm-gate` | Database and blobs |

## Development

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

`tools/redteam_safeguards.py` runs a set of dangerous and harmless tool calls
through the auto mode classifier against a live engine. It is not part of the
test suite, because it needs a model and its verdicts vary from run to run:

```sh
ENGINE_URL=http://localhost:8000 MODEL=<served model> \
  .venv/bin/python tools/redteam_safeguards.py 3
```

## License

MIT. See [LICENSE](LICENSE).
