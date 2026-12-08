"""Schema, content-addressed blob store, and request block splitting.

The whole point of this module is that a long conversation is mostly a repeat
of the previous turn. Storing each request whole costs hundreds of KB per turn
for a 100k-token prompt, and far more once images are in play (Claude Code
resends every live image on every turn). So nothing is stored whole: a request is split into its
natural blocks -- each tool definition, each system block, each message -- and
each block is stored once under the sha256 of its bytes. A request then costs
only its ordered list of hashes plus whatever blocks are genuinely new.

Images get the same treatment one level deeper: the base64 payload inside an
image block is replaced by a {"$blob": "<hash>"} reference and the decoded
bytes go to the blob store, so the same screenshot resent twenty times is one
file on disk, servable to the management UI with its real media type.

Reconstruction is exact: resolve the references and you have the original
request, byte for byte.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import re
import sqlite3
import time

# Blobs at or below this size live in SQLite; larger ones go to disk, where
# they can be served and pruned without rewriting database pages.
INLINE_MAX = 64 * 1024

SCHEMA = """
-- Only takes effect on a new database: freed pages are then returned to the
-- filesystem after each prune (see maintenance.py).
PRAGMA auto_vacuum=INCREMENTAL;
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS users (
  id          INTEGER PRIMARY KEY,
  name        TEXT    NOT NULL UNIQUE,
  email       TEXT,
  note        TEXT,
  created_at  REAL    NOT NULL,
  disabled    INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS keys (
  id          INTEGER PRIMARY KEY,
  user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  label       TEXT,
  -- prefix is NOT secret: it exists so a key can be named in logs and in the
  -- UI without the database ever holding anything that grants access.
  prefix      TEXT    NOT NULL,
  key_hash    TEXT    NOT NULL UNIQUE,
  created_at  REAL    NOT NULL,
  last_used   REAL,
  expires_at  REAL,
  revoked_at  REAL,
  -- Every limit is NULL for unlimited.
  max_concurrency          INTEGER,
  max_rpm                  INTEGER,
  max_input_tokens_day     INTEGER,
  max_output_tokens_day    INTEGER,
  -- Full body capture, per key, so a colleague can be logged more lightly
  -- than the owner without turning logging off for everyone.
  capture_bodies           INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS requests (
  id            INTEGER PRIMARY KEY,
  ts            REAL NOT NULL,
  key_id        INTEGER,
  user_id       INTEGER,
  client_ip     TEXT,
  session_id    TEXT,
  method        TEXT,
  path          TEXT,
  upstream      TEXT,
  model         TEXT,
  status        INTEGER,
  -- Set when this proxy refused the request itself, so a denial is never
  -- confused with an upstream error.
  denied        TEXT,
  streamed      INTEGER,
  input_tokens      INTEGER,
  output_tokens     INTEGER,
  cache_read_tokens INTEGER,
  cache_write_tokens INTEGER,
  ttft_ms       INTEGER,
  total_ms      INTEGER,
  stop_reason   TEXT,
  -- Skeleton of the request with every block replaced by its hash.
  skeleton_hash TEXT,
  response_hash TEXT,
  error         TEXT
);

CREATE INDEX IF NOT EXISTS idx_req_ts      ON requests(ts);
CREATE INDEX IF NOT EXISTS idx_req_key_ts  ON requests(key_id, ts);
CREATE INDEX IF NOT EXISTS idx_req_session ON requests(session_id, ts);

CREATE TABLE IF NOT EXISTS request_blocks (
  req_id   INTEGER NOT NULL REFERENCES requests(id) ON DELETE CASCADE,
  idx      INTEGER NOT NULL,
  section  TEXT    NOT NULL,
  role     TEXT,
  kind     TEXT,
  hash     TEXT    NOT NULL,
  -- Identity for divergence analysis: the exact hash above with
  -- cache_control removed, since a local engine never reads that field.
  prompt_hash TEXT,
  PRIMARY KEY (req_id, idx)
);

CREATE INDEX IF NOT EXISTS idx_rb_hash ON request_blocks(hash);

CREATE TABLE IF NOT EXISTS blobs (
  hash       TEXT PRIMARY KEY,
  media_type TEXT NOT NULL,
  len        INTEGER NOT NULL,
  first_seen REAL NOT NULL,
  -- NULL means the payload is on disk under blob_path().
  inline     BLOB
);

-- Notional pricing: what the logged traffic would have cost on a metered API.
-- Rules match requests.model with a glob; the first match by priority wins,
-- so a catch-all '*' at a high priority number acts as the default.
CREATE TABLE IF NOT EXISTS pricing (
  id                 INTEGER PRIMARY KEY,
  pattern            TEXT    NOT NULL,
  label              TEXT,
  -- USD per million tokens, one rate per usage counter.
  price_in           REAL    NOT NULL,
  price_cache_read   REAL    NOT NULL,
  price_cache_write  REAL    NOT NULL,
  price_out          REAL    NOT NULL,
  priority           INTEGER NOT NULL DEFAULT 100
);

-- A blob that points at other blobs ({"$blob": h} inside JSON: an image in a
-- message block, the files of a captured upload). Prune keeps every child of
-- a live parent; without this it took images away from requests it kept.
CREATE TABLE IF NOT EXISTS blob_refs (
  parent TEXT NOT NULL,
  child  TEXT NOT NULL,
  PRIMARY KEY (parent, child)
);
CREATE INDEX IF NOT EXISTS idx_blob_refs_child ON blob_refs(child);

CREATE TABLE IF NOT EXISTS settings (
  key   TEXT PRIMARY KEY,
  value TEXT
);

CREATE TABLE IF NOT EXISTS audit (
  id     INTEGER PRIMARY KEY,
  ts     REAL NOT NULL,
  actor  TEXT,
  action TEXT NOT NULL,
  detail TEXT
);
"""


def connect(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path, timeout=30, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    _migrate(conn)
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    """CREATE TABLE IF NOT EXISTS never adds a column to a table that is
    already there, so new columns are applied here. Each one is idempotent."""
    have = {r[1] for r in conn.execute("PRAGMA table_info(request_blocks)")}
    if "prompt_hash" not in have:
        conn.execute("ALTER TABLE request_blocks ADD COLUMN prompt_hash TEXT")
    done = conn.execute(
        "SELECT 1 FROM settings WHERE key='blob_refs_backfilled'").fetchone()
    if not done:
        _backfill_refs(conn)
        conn.execute("INSERT OR REPLACE INTO settings(key,value)"
                     " VALUES('blob_refs_backfilled', ?)", (str(time.time()),))


REF_RE = re.compile(rb'"\$blob":\s*"([0-9a-f]{64})"')


def _record_refs(conn: sqlite3.Connection, parent: str, data: bytes) -> None:
    for child in {m.group(1).decode() for m in REF_RE.finditer(data)}:
        conn.execute("INSERT OR IGNORE INTO blob_refs(parent,child) VALUES(?,?)",
                     (parent, child))


def _backfill_refs(conn: sqlite3.Connection) -> None:
    """One pass over the JSON blobs stored before blob_refs existed."""
    root = os.path.join(os.path.dirname(
        conn.execute("PRAGMA database_list").fetchone()[2]), "blobs")
    for h, inline in conn.execute(
            "SELECT hash,inline FROM blobs"
            " WHERE media_type LIKE 'application/json%'").fetchall():
        if inline is None:
            try:
                with open(os.path.join(root, h[:2], h[2:4], h), "rb") as fh:
                    inline = fh.read()
            except FileNotFoundError:
                continue
        if b'"$blob"' in inline:
            _record_refs(conn, h, bytes(inline))


class BlobStore:
    """Content-addressed storage. The hash is the identity, so a put of
    something already held is free and inherently idempotent."""

    def __init__(self, conn: sqlite3.Connection, root: str):
        self.conn = conn
        self.root = root
        os.makedirs(root, exist_ok=True)

    def _path(self, h: str) -> str:
        return os.path.join(self.root, h[:2], h[2:4], h)

    def put(self, data: bytes, media_type: str = "application/json") -> str:
        h = hashlib.sha256(data).hexdigest()
        row = self.conn.execute("SELECT 1 FROM blobs WHERE hash=?", (h,)).fetchone()
        if row:
            return h
        if media_type.startswith("application/json") and b'"$blob"' in data:
            _record_refs(self.conn, h, data)
        if len(data) <= INLINE_MAX:
            self.conn.execute(
                "INSERT OR IGNORE INTO blobs(hash,media_type,len,first_seen,inline)"
                " VALUES(?,?,?,?,?)",
                (h, media_type, len(data), time.time(), data),
            )
        else:
            p = self._path(h)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            # Write to a temporary name first: a reader must never see a
            # half-written blob under a hash that promises its contents.
            tmp = p + ".part"
            with open(tmp, "wb") as fh:
                fh.write(data)
            os.replace(tmp, p)
            self.conn.execute(
                "INSERT OR IGNORE INTO blobs(hash,media_type,len,first_seen,inline)"
                " VALUES(?,?,?,?,NULL)",
                (h, media_type, len(data), time.time()),
            )
        return h

    def get(self, h: str) -> tuple[bytes, str] | None:
        row = self.conn.execute(
            "SELECT media_type,inline FROM blobs WHERE hash=?", (h,)
        ).fetchone()
        if row is None:
            return None
        if row["inline"] is not None:
            return bytes(row["inline"]), row["media_type"]
        try:
            with open(self._path(h), "rb") as fh:
                return fh.read(), row["media_type"]
        except FileNotFoundError:
            return None

    def delete(self, h: str) -> None:
        try:
            os.unlink(self._path(h))
        except FileNotFoundError:
            pass
        self.conn.execute("DELETE FROM blobs WHERE hash=?", (h,))


def _strip_volatile(node):
    """Drop fields the upstream never sees in the rendered prompt."""
    if isinstance(node, dict):
        return {k: _strip_volatile(v) for k, v in node.items()
                if k != "cache_control"}
    if isinstance(node, list):
        return [_strip_volatile(v) for v in node]
    return node


def _canon_prompt(obj) -> bytes:
    return _canon(_strip_volatile(obj))


def _canon(obj) -> bytes:
    """Stable bytes for a parsed JSON value, so the same block always hashes
    the same. Key order is normalised here only -- never in what is forwarded
    upstream, which stays the client's original bytes."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode()


DATA_URL = re.compile(r"^data:([\w.+-]+/[\w.+-]+);base64,")


def _extract_media(node, store: BlobStore):
    """Replace base64 payloads with blob references, in place, returning the
    number of payloads extracted. Walks the whole block so it catches images,
    documents and any other base64 source shape without naming each one."""
    found = 0
    if isinstance(node, dict):
        # A reference this function produced is not media to extract again.
        # Without this the walk re-enters its own output: the stored $prefix
        # still matches DATA_URL, with nothing after it.
        if "$blob" in node:
            return 0
        # Responses API: an image arrives as a data URL string, not as a
        # {source: {type: "base64"}} object. The prefix is kept alongside the
        # reference so the original string can be rebuilt exactly.
        for k, v in list(node.items()):
            if isinstance(v, str):
                m = DATA_URL.match(v)
                if m and m.end() < len(v):
                    try:
                        raw = base64.b64decode(v[m.end():], validate=True)
                    except (binascii.Error, ValueError):
                        continue
                    node[k] = {"$blob": store.put(raw, m.group(1)),
                               "$prefix": v[:m.end()]}
                    found += 1
        src = node.get("source")
        if (
            isinstance(src, dict)
            and src.get("type") == "base64"
            and isinstance(src.get("data"), str)
        ):
            media = src.get("media_type") or "application/octet-stream"
            try:
                raw = base64.b64decode(src["data"], validate=True)
            except (binascii.Error, ValueError):
                raw = src["data"].encode()
                media = "text/plain"
            src["data"] = {"$blob": store.put(raw, media)}
            return 1
        for v in node.values():
            found += _extract_media(v, store)
    elif isinstance(node, list):
        for v in node:
            found += _extract_media(v, store)
    return found


def split_request(body: dict, store: BlobStore):
    """Split a Messages request into (skeleton, blocks).

    The skeleton keeps every scalar field (model, max_tokens, tool_choice,
    output_config...) and replaces tools/system/messages with hash lists, so
    diffing two turns is a list comparison and the first differing index is
    the block that broke the prefix.
    """
    blocks: list[tuple[str, str | None, str, str]] = []  # section, role, kind, hash

    def add(section: str, role: str | None, item) -> str:
        item = json.loads(json.dumps(item))  # own a copy before rewriting it
        kind = item.get("type") if isinstance(item, dict) else "raw"
        if isinstance(item, dict) and _extract_media(item, store):
            kind = kind or "media"
        h = store.put(_canon(item))
        ph = hashlib.sha256(_canon_prompt(item)).hexdigest()
        blocks.append((section, role, kind or "text", h, ph))
        return h

    skel: dict = {}
    for k, v in body.items():
        if k in ("tools", "system", "messages", "input", "instructions"):
            continue
        skel[k] = v

    if "tools" in body:
        tools = body["tools"]
        skel["tools"] = [add("tools", None, t) for t in tools] if isinstance(tools, list) else tools

    if "system" in body:
        sysv = body["system"]
        if isinstance(sysv, list):
            skel["system"] = [add("system", "system", b) for b in sysv]
        else:
            skel["system"] = [add("system", "system", {"type": "text", "text": sysv})]

    # Responses API: `instructions` plays the part of `system`.
    if "instructions" in body:
        ins = body["instructions"]
        if isinstance(ins, list):
            skel["instructions"] = [add("system", "system", b) for b in ins]
        elif ins is not None:
            skel["instructions"] = [add("system", "system",
                                        {"type": "text", "text": ins})]

    # Responses API: `input` plays the part of `messages`, but its items are
    # typed -- message, function_call, function_call_output -- and only the
    # message ones carry a content list.
    if "input" in body:
        inp = body["input"]
        if isinstance(inp, str):
            skel["input"] = [{"role": "user",
                              "content": [add("messages", "user",
                                              {"type": "text", "text": inp})]}]
        elif isinstance(inp, list):
            out = []
            for item in inp:
                if not isinstance(item, dict):
                    out.append({"role": None,
                                "content": [add("messages", None, item)]})
                    continue
                role = item.get("role")
                content = item.get("content")
                if isinstance(content, list):
                    out.append({"role": role,
                                "content": [add("messages", role, b)
                                            for b in content]})
                else:
                    # function_call and function_call_output have no content
                    # list: the item itself is the block.
                    out.append({"role": role or item.get("type"),
                                "content": [add("messages", role, item)]})
            skel["input"] = out

    if "messages" in body and isinstance(body["messages"], list):
        out = []
        for m in body["messages"]:
            role = m.get("role") if isinstance(m, dict) else None
            content = m.get("content") if isinstance(m, dict) else None
            if isinstance(content, list):
                out.append({"role": role,
                            "content": [add("messages", role, b) for b in content]})
            else:
                out.append({"role": role,
                            "content": [add("messages", role,
                                            {"type": "text", "text": content})]})
        skel["messages"] = out

    return skel, blocks


def resolve(obj, store: BlobStore):
    """Inverse of _extract_media: turn blob references back into base64, so a
    stored request can be handed back exactly as it arrived."""
    if isinstance(obj, dict):
        if set(obj.keys()) == {"$blob"}:
            got = store.get(obj["$blob"])
            return base64.b64encode(got[0]).decode() if got else None
        if set(obj.keys()) == {"$blob", "$prefix"}:
            got = store.get(obj["$blob"])
            return (obj["$prefix"] + base64.b64encode(got[0]).decode()
                    if got else None)
        return {k: resolve(v, store) for k, v in obj.items()}
    if isinstance(obj, list):
        return [resolve(v, store) for v in obj]
    return obj


# ------------------------------------------------------------------ audio

AUDIO_EXT = {
    "wav": "audio/wav", "ogg": "audio/ogg", "oga": "audio/ogg", "opus": "audio/ogg",
    "mp3": "audio/mpeg", "mpga": "audio/mpeg", "mpeg": "audio/mpeg",
    "m4a": "audio/mp4", "mp4": "audio/mp4", "aac": "audio/aac",
    "webm": "audio/webm", "flac": "audio/flac",
}


def _form_parts(raw: bytes, content_type: str):
    """Yield (name, filename, content_type, value) for each multipart part.
    Same splitting as gateway.multipart_field: good enough for what clients
    send, and any surprise only costs the capture, never the request."""
    boundary = None
    for param in content_type.split(";")[1:]:
        k, _, v = param.strip().partition("=")
        if k.lower() == "boundary":
            boundary = v.strip('"')
    if not boundary:
        return
    for part in raw.split(b"--" + boundary.encode()):
        head, sep, value = part.partition(b"\r\n\r\n")
        if not sep:
            continue
        if value.endswith(b"\r\n"):
            value = value[:-2]
        hdr = head.decode("utf-8", "replace")
        name = re.search(r'\bname="([^"]*)"', hdr)
        fname = re.search(r'\bfilename="([^"]*)"', hdr)
        ctype = re.search(r"(?im)^content-type:\s*([^\s;]+)", hdr)
        yield (name.group(1) if name else None,
               fname.group(1) if fname else None,
               ctype.group(1).lower() if ctype else None, value)


def audio_media_type(filename: str | None, declared: str | None) -> str:
    """Clients often send application/octet-stream; the extension is a better
    guide to what a browser can play."""
    if declared and declared.startswith(("audio/", "video/")):
        return declared
    ext = (filename or "").rsplit(".", 1)[-1].lower()
    return AUDIO_EXT.get(ext, declared or "application/octet-stream")


def split_form(raw: bytes, content_type: str, store: BlobStore):
    """Capture an audio upload: the file goes to the blob store with its real
    media type and becomes the request's one block; the text fields form the
    skeleton. Returns (skeleton, blocks) like split_request."""
    form: dict = {}
    files: list[dict] = []
    blocks = []
    for name, fname, ctype, value in _form_parts(raw, content_type):
        if name is None:
            continue
        if fname is not None:
            media = audio_media_type(fname, ctype)
            h = store.put(value, media)
            files.append({"field": name, "filename": fname,
                          "content_type": media, "$blob": h})
            blocks.append(("messages", "user", "input_audio", h, h))
        elif len(value) <= 64 * 1024:
            v = value.decode("utf-8", "replace")
            # Repeated fields (timestamp_granularities[]) become lists.
            if name in form:
                form[name] = (form[name] if isinstance(form[name], list)
                              else [form[name]]) + [v]
            else:
                form[name] = v
    return {"form": form, "files": files}, blocks


def _ulaw(b: int) -> int:
    b = ~b & 0xFF
    t = (((b & 0x0F) << 3) + 0x84) << ((b & 0x70) >> 4)
    return (0x84 - t) if b & 0x80 else (t - 0x84)


def _alaw(b: int) -> int:
    b ^= 0x55
    t = (b & 0x0F) << 4
    seg = (b & 0x70) >> 4
    t = t + 8 if seg == 0 else ((t + 0x108) << (seg - 1))
    return t if b & 0x80 else -t


_G711 = {
    "ulaw": [_ulaw(i).to_bytes(2, "little", signed=True) for i in range(256)],
    "alaw": [_alaw(i).to_bytes(2, "little", signed=True) for i in range(256)],
}


def pcm16_wav(pcm: bytes, rate: int) -> bytes:
    """Mono 16-bit PCM in a WAV container, playable by any browser."""
    import struct
    return (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt "
            + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
            + b"data" + struct.pack("<I", len(pcm)) + pcm)


def realtime_wav(audio: bytes, fmt: str, rate: int) -> bytes:
    """What a realtime client streamed, as one WAV. G.711 is expanded to PCM
    because browsers do not reliably play u-law/A-law WAVs."""
    if fmt in _G711:
        table = _G711[fmt]
        audio = b"".join(table[x] for x in audio)
        rate = 8000
    return pcm16_wav(audio[: len(audio) & ~1], rate)
