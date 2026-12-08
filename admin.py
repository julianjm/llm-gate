"""Management plane: users, keys, limits, consumption, and the log viewer.

Runs on its own port so it never has to be published to the internet. It has
its own credential regardless, because "not exposed" is a deployment claim and
this process cannot verify it.

The viewer is the reason the capture exists. Three things it can answer that
nothing else here can:

  * what exactly did a client send, including every image, reconstructed
    byte for byte from the block store;
  * which block first differs between two consecutive turns of a session --
    that is the block that broke the prefix cache and cost a full re-prefill;
  * what a key has consumed, with cached tokens counted separately, since
    they cost roughly a tenth of fresh ones.
"""

from __future__ import annotations

import fnmatch
import hmac
import json
import os
import sqlite3
import time

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, HTMLResponse, Response
from starlette.routing import Route

import gateway as gw_mod
import maintenance
import store as store_mod

UI_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui.html")

# Reference list prices, USD per MTok, as published in October 2026: input,
# cache read, 5-minute cache write (1.25x input), output. They only fill the
# pricing form; nothing is applied until it is saved as a rule. Haiku 5.5
# doubles past 100K prompt tokens, which a flat rate cannot express.
PRESETS = [
    {"label": "Claude Fable 5.1", "price_in": 10.0, "price_cache_read": 0.25,
     "price_cache_write": 12.5, "price_out": 50.0},
    {"label": "Claude Opus 5.5", "price_in": 4.0, "price_cache_read": 0.20,
     "price_cache_write": 5.0, "price_out": 20.0},
    {"label": "Claude Sonnet 5.5", "price_in": 2.0, "price_cache_read": 0.20,
     "price_cache_write": 2.5, "price_out": 10.0},
    {"label": "Claude Haiku 5.5 (prompts <=100K)", "price_in": 0.10,
     "price_cache_read": 0.01, "price_cache_write": 0.125, "price_out": 0.50},
]

PRICE_FIELDS = ("price_in", "price_cache_read", "price_cache_write", "price_out")


class Pricer:
    """Turns usage counters into notional USD under the saved rules.

    The counters follow the Anthropic meaning everywhere in this schema --
    input_tokens excludes both cache reads and cache writes -- so the four
    are disjoint and each is priced exactly once."""

    def __init__(self, rules: list[dict], fresh_as_write: bool):
        self.rules = rules
        self.fresh_as_write = fresh_as_write
        self._match: dict = {}

    def rule_for(self, model):
        if model not in self._match:
            self._match[model] = next(
                (r for r in self.rules
                 if fnmatch.fnmatchcase(model or "", r["pattern"])), None)
        return self._match[model]

    def cost(self, model, i, cr, cw, o) -> dict:
        i, cr, cw, o = i or 0, cr or 0, cw or 0, o or 0
        r = self.rule_for(model)
        if r is None:
            return {"usd": 0.0, "in": 0.0, "cache_read": 0.0,
                    "cache_write": 0.0, "out": 0.0, "no_cache": 0.0,
                    "unpriced_tokens": i + cr + cw + o}
        # A local engine caches without being asked, so it never reports
        # writes. A metered API bills the uncached part of a request that
        # carries cache_control as a write, which this option reproduces.
        p_fresh = r["price_cache_write"] if self.fresh_as_write else r["price_in"]
        out = {
            "in": i / 1e6 * p_fresh,
            "cache_read": cr / 1e6 * r["price_cache_read"],
            "cache_write": cw / 1e6 * r["price_cache_write"],
            "out": o / 1e6 * r["price_out"],
            # The same traffic with no prefix cache at all, for comparison.
            "no_cache": (i + cr + cw) / 1e6 * r["price_in"] + o / 1e6 * r["price_out"],
            "unpriced_tokens": 0,
        }
        out["usd"] = out["in"] + out["cache_read"] + out["cache_write"] + out["out"]
        return out


def _add_cost(acc: dict | None, c: dict) -> dict:
    if acc is None:
        return dict(c)
    for k, v in c.items():
        acc[k] = acc.get(k, 0) + v
    return acc


def _round_cost(c: dict | None) -> dict:
    c = c or {"usd": 0.0, "in": 0.0, "cache_read": 0.0, "cache_write": 0.0,
              "out": 0.0, "no_cache": 0.0, "unpriced_tokens": 0}
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in c.items()}


# Usage counters summed per (group, model): cost has to be computed per model
# before it is summed, since one key or session can span several models.
COST_SUMS = (" r.model AS model,"
             " COALESCE(SUM(r.input_tokens),0) AS i,"
             " COALESCE(SUM(r.cache_read_tokens),0) AS cr,"
             " COALESCE(SUM(r.cache_write_tokens),0) AS cw,"
             " COALESCE(SUM(r.output_tokens),0) AS o")


def build(conn, blobs, cfg) -> Starlette:
    admin_key = cfg["admin_key"]

    # First start with this table: seed the catch-all from the env rates the
    # usage page already used, so the numbers it shows do not move.
    if conn.execute("SELECT COUNT(*) FROM pricing").fetchone()[0] == 0:
        conn.execute(
            "INSERT INTO pricing(pattern,label,price_in,price_cache_read,"
            "price_cache_write,price_out,priority) VALUES('*',?,?,?,?,?,1000)",
            ("Default (from env)", cfg["price_in"], cfg["price_cached"],
             cfg["price_in"] * 1.25, cfg["price_out"]))

    def pricer() -> Pricer:
        # Read on every call: a saved change shows up on the next page load,
        # and the table is a handful of rows.
        rules = [dict(r) for r in conn.execute(
            "SELECT * FROM pricing ORDER BY priority, id")]
        row = conn.execute(
            "SELECT value FROM settings WHERE key='fresh_as_write'").fetchone()
        return Pricer(rules, bool(row and row["value"] == "1"))

    def costs_by(group_sql: str, where: str = "", args=()) -> dict:
        """{group value: summed cost} for an expression over requests r."""
        p = pricer()
        acc: dict = {}
        for row in conn.execute(
                f"SELECT {group_sql} AS g, {COST_SUMS} FROM requests r"
                + (f" WHERE {where}" if where else "")
                + " GROUP BY g, r.model", args):
            acc[row["g"]] = _add_cost(
                acc.get(row["g"]),
                p.cost(row["model"], row["i"], row["cr"], row["cw"], row["o"]))
        return {k: _round_cost(v) for k, v in acc.items()}

    def authed(request: Request) -> bool:
        auth = request.headers.get("authorization", "")
        presented = request.headers.get("x-admin-key") or (
            auth[7:] if auth.lower().startswith("bearer ") else "")
        return bool(presented) and hmac.compare_digest(presented, admin_key)

    def guard(request: Request):
        if not authed(request):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return None

    def audit(request: Request, action: str, detail: str = "") -> None:
        conn.execute(
            "INSERT INTO audit(ts,actor,action,detail) VALUES(?,?,?,?)",
            (time.time(), request.client.host if request.client else "?",
             action, detail))

    def rows(sql: str, args=()) -> list[dict]:
        return [dict(r) for r in conn.execute(sql, args).fetchall()]

    # ------------------------------------------------------------------ UI

    async def ui(request: Request):
        # The page itself is public; every API call under it needs the key,
        # which the page asks for and keeps in sessionStorage only.
        with open(UI_PATH, encoding="utf-8") as fh:
            return HTMLResponse(fh.read())

    # --------------------------------------------------------------- users

    async def users_list(request: Request):
        if (r := guard(request)):
            return r
        return JSONResponse(rows(
            "SELECT u.*,"
            " (SELECT COUNT(*) FROM keys k WHERE k.user_id=u.id AND k.revoked_at IS NULL)"
            "   AS active_keys"
            " FROM users u ORDER BY u.name"))

    async def users_create(request: Request):
        if (r := guard(request)):
            return r
        d = await request.json()
        name = (d.get("name") or "").strip()
        if not name:
            return JSONResponse({"error": "name required"}, status_code=400)
        try:
            cur = conn.execute(
                "INSERT INTO users(name,email,note,created_at) VALUES(?,?,?,?)",
                (name, d.get("email"), d.get("note"), time.time()))
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        audit(request, "user_create", name)
        return JSONResponse({"id": cur.lastrowid, "name": name})

    async def users_update(request: Request):
        if (r := guard(request)):
            return r
        uid = int(request.path_params["uid"])
        d = await request.json()
        fields = {k: v for k, v in d.items()
                  if k in ("name", "email", "note", "disabled")}
        if "name" in fields:
            fields["name"] = (fields["name"] or "").strip()
            if not fields["name"]:
                return JSONResponse({"error": "name required"}, status_code=400)
        if fields:
            sets = ",".join(f"{k}=?" for k in fields)
            try:
                conn.execute(f"UPDATE users SET {sets} WHERE id=?",
                             (*fields.values(), uid))
            except sqlite3.IntegrityError:
                return JSONResponse({"error": "another user already has that name"},
                                    status_code=409)
            audit(request, "user_update", f"{uid}: {json.dumps(fields)}")
        return JSONResponse({"ok": True})

    async def users_delete(request: Request):
        if (r := guard(request)):
            return r
        uid = int(request.path_params["uid"])
        # Keys cascade; request history is kept on purpose, with key_id left
        # dangling, so deleting a user never erases what was consumed.
        conn.execute("DELETE FROM users WHERE id=?", (uid,))
        audit(request, "user_delete", str(uid))
        return JSONResponse({"ok": True})

    # ---------------------------------------------------------------- keys

    LIMIT_FIELDS = ("max_concurrency", "max_rpm", "max_input_tokens_day",
                    "max_output_tokens_day", "capture_bodies")

    async def keys_list(request: Request):
        if (r := guard(request)):
            return r
        out = rows(
            "SELECT k.*, u.name AS user_name,"
            " (SELECT COUNT(*) FROM requests r WHERE r.key_id=k.id) AS requests,"
            " (SELECT COALESCE(SUM(input_tokens),0) FROM requests r"
            "    WHERE r.key_id=k.id) AS in_tokens,"
            " (SELECT COALESCE(SUM(output_tokens),0) FROM requests r"
            "    WHERE r.key_id=k.id) AS out_tokens,"
            " (SELECT COALESCE(SUM(cache_read_tokens),0) FROM requests r"
            "    WHERE r.key_id=k.id) AS cached_tokens"
            " FROM keys k JOIN users u ON u.id=k.user_id"
            " ORDER BY k.revoked_at IS NOT NULL, k.created_at DESC")
        cost = costs_by("r.key_id", "r.key_id IS NOT NULL")
        for k in out:
            k["cost"] = cost.get(k["id"]) or _round_cost(None)
        return JSONResponse(out)

    async def keys_create(request: Request):
        if (r := guard(request)):
            return r
        d = await request.json()
        uid = d.get("user_id")
        if not uid:
            return JSONResponse({"error": "user_id required"}, status_code=400)
        full, prefix, h = gw_mod.new_key()
        expires = None
        if d.get("expires_days"):
            expires = time.time() + float(d["expires_days"]) * 86400
        cur = conn.execute(
            "INSERT INTO keys(user_id,label,prefix,key_hash,created_at,expires_at,"
            "max_concurrency,max_rpm,max_input_tokens_day,max_output_tokens_day,"
            "capture_bodies)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (uid, d.get("label"), prefix, h, time.time(), expires,
             d.get("max_concurrency"), d.get("max_rpm"),
             d.get("max_input_tokens_day"), d.get("max_output_tokens_day"),
             int(d.get("capture_bodies", 1))))
        audit(request, "key_create", f"user={uid} prefix={prefix}")
        # The only time the full key exists outside the client's hands.
        return JSONResponse({"id": cur.lastrowid, "key": full, "prefix": prefix})

    async def keys_update(request: Request):
        if (r := guard(request)):
            return r
        kid = int(request.path_params["kid"])
        d = await request.json()
        fields = {k: v for k, v in d.items() if k in LIMIT_FIELDS or k == "label"}
        if fields:
            sets = ",".join(f"{k}=?" for k in fields)
            conn.execute(f"UPDATE keys SET {sets} WHERE id=?",
                         (*fields.values(), kid))
            audit(request, "key_update", f"{kid}: {json.dumps(fields)}")
        return JSONResponse({"ok": True})

    async def keys_revoke(request: Request):
        if (r := guard(request)):
            return r
        kid = int(request.path_params["kid"])
        conn.execute("UPDATE keys SET revoked_at=? WHERE id=?", (time.time(), kid))
        audit(request, "key_revoke", str(kid))
        # Revocation is immediate: the gateway reads the row on every request
        # and caches nothing.
        return JSONResponse({"ok": True})

    async def keys_delete(request: Request):
        """Remove a revoked key from the list. Only a revoked one: deleting
        must never be the way a working key stops working, so that revoking
        stays the single, audited act that cuts access. Its requests stay in
        the log, still attributed to the user."""
        if (r := guard(request)):
            return r
        kid = int(request.path_params["kid"])
        row = conn.execute("SELECT prefix, revoked_at FROM keys WHERE id=?",
                           (kid,)).fetchone()
        if row is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        if not row["revoked_at"]:
            return JSONResponse({"error": "revoke the key before deleting it"},
                                status_code=409)
        conn.execute("DELETE FROM keys WHERE id=?", (kid,))
        audit(request, "key_delete", f"{kid} prefix={row['prefix']}")
        return JSONResponse({"ok": True})

    # ------------------------------------------------------------ requests

    def page_args(q, default_sort: str, sorts: dict) -> tuple[str, int]:
        """ORDER BY and LIMIT from ?sort=&dir=&limit=, whitelisted. Rows with
        no value for the sort column go last whichever the direction."""
        col = sorts.get(q.get("sort") or default_sort) or sorts[default_sort]
        direction = "ASC" if q.get("dir") == "asc" else "DESC"
        limit = max(1, min(int(q.get("limit") or 200), 5000))
        return f" ORDER BY ({col}) IS NULL, {col} {direction}", limit

    def hit_sql(cached: str, fresh: str) -> str:
        return (f"CAST({cached} AS REAL) / NULLIF(COALESCE({cached},0)"
                f" + COALESCE({fresh},0), 0)")

    # The classifier's own rows carry a note, "for request N", in the error
    # column; only what follows "; " there is an actual failure.
    REAL_ERROR = ("COALESCE(r.error NOT GLOB 'for request *'"
                  " OR r.error GLOB 'for request *;*', 0)")

    REQUEST_SORTS = {
        "id": "r.id", "ts": "r.ts", "user": "u.name", "model": "r.model",
        "path": "r.path", "status": "COALESCE(r.denied, r.status)",
        "in": "r.input_tokens", "cached": "r.cache_read_tokens",
        "hit": hit_sql("r.cache_read_tokens", "r.input_tokens"),
        "out": "r.output_tokens", "ttft": "r.ttft_ms", "total": "r.total_ms",
        "stop": "r.stop_reason", "session": "r.session_id",
    }

    async def requests_list(request: Request):
        """One page of the log, newest first unless ?sort says otherwise.
        Answers {rows, more}: `more` says whether a bigger limit would show
        more rows."""
        if (r := guard(request)):
            return r
        q = request.query_params
        where, args = [], []
        if q.get("key_id"):
            where.append("r.key_id=?"); args.append(int(q["key_id"]))
        if q.get("user_id"):
            where.append("r.user_id=?"); args.append(int(q["user_id"]))
        if q.get("session"):
            where.append("r.session_id=?"); args.append(q["session"])
        if q.get("model"):
            where.append("r.model=?"); args.append(q["model"])
        if q.get("path"):
            where.append("r.path=?"); args.append(q["path"])
        status = q.get("status")
        if status == "denied":
            where.append("r.denied IS NOT NULL")
        elif status == "errors":
            where.append(f"r.denied IS NULL AND (r.status>=400 OR {REAL_ERROR})")
        elif status == "ok":
            where.append(f"r.denied IS NULL AND r.status<400 AND NOT {REAL_ERROR}")
        if q.get("slow_ms"):
            where.append("r.ttft_ms>=?"); args.append(int(q["slow_ms"]))
        order, limit = page_args(q, "id", REQUEST_SORTS)
        sql = ("SELECT r.*, u.name AS user_name, k.prefix AS key_prefix, k.label AS key_label"
               " FROM requests r LEFT JOIN users u ON u.id=r.user_id"
               " LEFT JOIN keys k ON k.id=r.key_id")
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += order + ", r.id DESC LIMIT ?"
        out = rows(sql, (*args, limit + 1))
        p = pricer()
        for x in out:
            x["cost"] = _round_cost(p.cost(x["model"], x["input_tokens"],
                                           x["cache_read_tokens"],
                                           x["cache_write_tokens"],
                                           x["output_tokens"]))
        return JSONResponse({"rows": out[:limit], "more": len(out) > limit})

    async def filter_options(request: Request):
        """What the filter bars offer: every user, key, model and path seen."""
        if (r := guard(request)):
            return r
        return JSONResponse({
            "users": rows("SELECT id, name FROM users ORDER BY name"),
            "keys": rows("SELECT k.id, k.user_id, k.prefix, k.label, u.name AS user_name"
                         " FROM keys k JOIN users u ON u.id=k.user_id"
                         " ORDER BY u.name, k.created_at DESC"),
            "models": [x["model"] for x in rows(
                "SELECT model FROM requests WHERE model IS NOT NULL"
                " GROUP BY model ORDER BY MAX(id) DESC")],
            "paths": [x["path"] for x in rows(
                "SELECT path FROM requests WHERE path IS NOT NULL"
                " GROUP BY path ORDER BY COUNT(*) DESC")],
        })

    async def request_detail(request: Request):
        if (r := guard(request)):
            return r
        rid = int(request.path_params["rid"])
        row = conn.execute(
            "SELECT r.*, u.name AS user_name, k.prefix AS key_prefix, k.label AS key_label"
            " FROM requests r LEFT JOIN users u ON u.id=r.user_id"
            " LEFT JOIN keys k ON k.id=r.key_id WHERE r.id=?", (rid,)).fetchone()
        if row is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        out = dict(row)
        out["cost"] = _round_cost(pricer().cost(
            row["model"], row["input_tokens"], row["cache_read_tokens"],
            row["cache_write_tokens"], row["output_tokens"]))

        skel = None
        if row["skeleton_hash"]:
            got = blobs.get(row["skeleton_hash"])
            if got:
                skel = json.loads(got[0])
        out["skeleton"] = skel

        # Blocks are returned with a preview and, for anything binary, the
        # blob URL the UI renders directly -- that is how images are viewed.
        bl = []
        for b in conn.execute(
            "SELECT rb.req_id, rb.idx, rb.section, rb.role, rb.kind,"
            " lower(hex(rb.hash)) AS hash, bl.media_type, bl.len"
            " FROM request_blocks rb LEFT JOIN blobs bl ON bl.hash=rb.hash"
            " WHERE rb.req_id=? ORDER BY rb.idx", (rid,)
        ).fetchall():
            item = dict(b)
            mt = b["media_type"] or ""
            if mt and not mt.startswith(("application/json", "text/")):
                # A captured upload (audio) is its own block: hand the UI the
                # blob to play instead of reading megabytes for a preview.
                item["media"] = [b["hash"]]
                item["preview"] = ""
                item["truncated"] = False
                bl.append(item)
                continue
            got = blobs.get(b["hash"])
            if got:
                try:
                    parsed = json.loads(got[0])
                except ValueError:
                    parsed = got[0].decode("utf-8", "replace")
                item["media"] = _media_refs(parsed)
                item["preview"] = _preview(parsed)
                # No full payload here: the page fetches /api/blob/<hash> when
                # a block is expanded. `len` tells it what it is about to ask
                # for, and `truncated` whether asking is worth it at all.
                item["truncated"] = (b["len"] or 0) > len(item["preview"])
            bl.append(item)
        out["blocks"] = bl

        media_row = (conn.execute("SELECT media_type FROM blobs WHERE hash=unhex(?)",
                                  (row["response_hash"],)).fetchone()
                     if row["response_hash"] else None)
        if media_row and media_row["media_type"].startswith(("audio/", "video/")):
            # Speech: the reply is audio. The UI plays it; reading it as text
            # would only produce noise.
            out["response_media"] = row["response_hash"]
        elif row["response_hash"]:
            got = blobs.get(row["response_hash"])
            if got:
                txt = got[0].decode("utf-8", "replace")
                # Head only; the rest is one click away through /api/blob.
                out["response"] = txt[:8000]
                out["response_len"] = len(txt)
                # Readable form, appended to the transcript. The raw payload
                # stays available for whatever this cannot represent.
                out["response_turns"] = [
                    {"kind": p_["kind"], "text": p_["text"][:20000],
                     "len": len(p_["text"])}
                    for p_ in _decode_response(got[0], row["path"] or "")]
        return JSONResponse(out)

    async def request_raw(request: Request):
        """The original request, reassembled exactly as the client sent it."""
        if (r := guard(request)):
            return r
        rid = int(request.path_params["rid"])
        row = conn.execute("SELECT skeleton_hash FROM requests WHERE id=?",
                           (rid,)).fetchone()
        if not row or not row["skeleton_hash"]:
            return JSONResponse({"error": "no body captured"}, status_code=404)
        got = blobs.get(row["skeleton_hash"])
        skel = json.loads(got[0])

        def expand(h):
            g = blobs.get(h)
            return store_mod.resolve(json.loads(g[0]), blobs) if g else None

        body = {k: v for k, v in skel.items()
                if k not in ("tools", "system", "messages", "input",
                             "instructions")}
        if "tools" in skel:
            body["tools"] = [expand(h) for h in skel["tools"]]
        for section in ("system", "instructions"):
            if section in skel:
                body[section] = [expand(h) for h in skel[section]]
        for section in ("messages", "input"):
            if section in skel:
                body[section] = [{"role": m["role"],
                                  "content": [expand(h) for h in m["content"]]}
                                 for m in skel[section]]
        return JSONResponse(body)

    SESSION_SORTS = {
        "ts": "MAX(r.ts)", "started": "MIN(r.ts)", "session": "r.session_id",
        "model": "MAX(r.model)", "turns": "COUNT(*)",
        "status": "SUM(CASE WHEN r.denied IS NOT NULL OR r.status>=400 THEN 1 ELSE 0 END)",
        "in": "SUM(r.input_tokens)", "cached": "SUM(r.cache_read_tokens)",
        "hit": hit_sql("SUM(r.cache_read_tokens)", "SUM(r.input_tokens)"),
        "out": "SUM(r.output_tokens)", "ttft": "AVG(r.ttft_ms)",
        "max_ttft": "MAX(r.ttft_ms)", "duration": "MAX(r.ts)-MIN(r.ts)",
    }

    async def sessions_list(request: Request):
        """Sessions, most recently active first unless ?sort says otherwise.
        Filters select whole sessions: a session with one error is listed
        with all its turns counted. Answers {rows, more}."""
        if (r := guard(request)):
            return r
        q = request.query_params
        where = ["r.session_id IS NOT NULL"]
        having = []
        args: list = []
        if q.get("key_id"):
            where.append("r.key_id=?")
            args.append(int(q["key_id"]))
        if q.get("user_id"):
            where.append("r.user_id=?")
            args.append(int(q["user_id"]))
        if q.get("model"):
            where.append("r.session_id IN (SELECT session_id FROM requests"
                         " WHERE model=? AND session_id IS NOT NULL)")
            args.append(q["model"])
        if q.get("status") == "errors":
            having.append("SUM(CASE WHEN r.denied IS NOT NULL OR r.status>=400"
                          " THEN 1 ELSE 0 END) > 0")
        if q.get("cold"):
            # Sessions that never got the prefix cache working are the ones
            # worth opening, so they can be asked for directly.
            having.append("COUNT(*) > 1 AND COALESCE("
                          + hit_sql("SUM(r.cache_read_tokens)", "SUM(r.input_tokens)")
                          + ", 0) < 0.5")
        order, limit = page_args(q, "ts", SESSION_SORTS)
        sql = (
            "SELECT r.session_id,"
            " COUNT(*) AS turns,"
            " MIN(r.ts) AS first_ts, MAX(r.ts) AS last_ts,"
            " COALESCE(SUM(r.input_tokens),0) AS in_tok,"
            " COALESCE(SUM(r.cache_read_tokens),0) AS cached_tok,"
            " COALESCE(SUM(r.cache_write_tokens),0) AS cwrite_tok,"
            " COALESCE(SUM(r.output_tokens),0) AS out_tok,"
            " CAST(AVG(r.ttft_ms) AS INTEGER) AS avg_ttft,"
            " MAX(r.ttft_ms) AS max_ttft,"
            " SUM(CASE WHEN r.denied IS NULL AND r.status>=400 THEN 1 ELSE 0 END) AS errors,"
            " SUM(CASE WHEN r.denied IS NOT NULL THEN 1 ELSE 0 END) AS denied,"
            " MAX(r.user_id) AS user_id, MAX(r.key_id) AS key_id,"
            " MAX(r.model) AS model,"
            " COUNT(DISTINCT r.model) AS models"
            " FROM requests r WHERE " + " AND ".join(where) +
            " GROUP BY r.session_id"
            + (" HAVING " + " AND ".join(having) if having else "")
            + order + " LIMIT ?")
        out = rows(sql, (*args, limit + 1))
        more = len(out) > limit
        out = out[:limit]

        names = {r_["id"]: r_["name"] for r_ in rows("SELECT id,name FROM users")}
        keys_ = {r_["id"]: r_ for r_ in rows("SELECT id,prefix,label FROM keys")}
        sids = [s["session_id"] for s in out]
        cost = {}
        # Bound the IN list: SQLite caps host parameters per statement.
        for i in range(0, len(sids), 500):
            part = sids[i:i + 500]
            cost.update(costs_by("r.session_id",
                                 f"r.session_id IN ({','.join('?' * len(part))})",
                                 tuple(part)))
        for s in out:
            s["user_name"] = names.get(s["user_id"])
            k_ = keys_.get(s["key_id"]) or {}
            s["key_prefix"] = k_.get("prefix")
            s["key_label"] = k_.get("label")
            s["cost"] = cost.get(s["session_id"]) or _round_cost(None)
            s["duration_s"] = int(s["last_ts"] - s["first_ts"])
        return JSONResponse({"rows": out, "more": more})

    async def session_view(request: Request):
        """Turns of one conversation, each with the first block index that
        differs from the previous turn. A divergence at index 3 of 400 means
        everything after it was re-prefilled."""
        if (r := guard(request)):
            return r
        sid = request.path_params["sid"]
        reqs = rows(
            "SELECT r.id,r.ts,r.path,r.model,r.input_tokens,r.output_tokens,"
            "r.cache_read_tokens,r.cache_write_tokens,r.ttft_ms,r.total_ms,r.status,"
            "r.denied,r.error,r.stop_reason,r.key_id,u.name AS user_name,"
            "k.prefix AS key_prefix,k.label AS key_label"
            " FROM requests r LEFT JOIN users u ON u.id=r.user_id"
            " LEFT JOIN keys k ON k.id=r.key_id"
            " WHERE r.session_id=? ORDER BY r.id", (sid,))
        threads: dict[str, int] = {}
        last: dict[int, tuple[int, list[str]]] = {}
        p = pricer()
        total = None
        for r_ in reqs:
            c = p.cost(r_["model"], r_["input_tokens"], r_["cache_read_tokens"],
                       r_["cache_write_tokens"], r_["output_tokens"])
            r_["cost"] = _round_cost(c)
            total = _add_cost(total, c)
            hashes = [x["h"] for x in rows(
                "SELECT COALESCE(prompt_hash,hash) AS h FROM request_blocks"
                " WHERE req_id=? ORDER BY idx",
                (r_["id"],))]
            r_["blocks"] = len(hashes)
            r_["tools"] = sum(1 for x in rows(
                "SELECT section FROM request_blocks WHERE req_id=?", (r_["id"],))
                if x["section"] == "tools")

            if not hashes:
                r_.update(thread=None, diverges_at=None, compared_to=None,
                          reused_pct=None)
                continue

            # The first block identifies the thread: the conversation and the
            # auxiliary calls never share it.
            key = hashes[0]
            if key not in threads:
                threads[key] = len(threads) + 1
            tid = threads[key]
            r_["thread"] = tid

            prev = last.get(tid)
            if prev is None:
                # First request of its thread: nothing to compare against,
                # which is not the same as diverging at 0.
                r_.update(diverges_at=None, compared_to=None, reused_pct=None)
            else:
                prev_id, prev_hashes = prev
                d = next((i for i, (a, b) in enumerate(zip(prev_hashes, hashes))
                          if a != b), None)
                if d is None and len(hashes) != len(prev_hashes):
                    d = min(len(prev_hashes), len(hashes))
                r_["diverges_at"] = d
                r_["compared_to"] = prev_id
                r_["reused_pct"] = (round(d * 100 / len(prev_hashes), 1)
                                    if d is not None and prev_hashes else 100.0)
            last[tid] = (r_["id"], hashes)
        return JSONResponse({"session": sid, "turns": reqs,
                             "threads": len(threads),
                             "cost": _round_cost(total)})

    async def diff_requests(request: Request):
        if (r := guard(request)):
            return r
        a = int(request.query_params["a"])
        b = int(request.query_params["b"])

        def blist(rid):
            return rows("SELECT idx,section,role,kind,lower(hex(hash)) AS hash,"
                        " COALESCE(prompt_hash,hash) AS phash"
                        " FROM request_blocks"
                        " WHERE req_id=? ORDER BY idx", (rid,))
        la, lb = blist(a), blist(b)
        first = None
        for i in range(max(len(la), len(lb))):
            ha = la[i]["phash"] if i < len(la) else None
            hb = lb[i]["phash"] if i < len(lb) else None
            if ha != hb:
                first = i
                break
        out = {"a": a, "b": b, "blocks_a": len(la), "blocks_b": len(lb),
               "first_divergence": first, "detail": []}
        if first is not None:
            for i in range(first, min(first + 3, max(len(la), len(lb)))):
                ea = la[i] if i < len(la) else None
                eb = lb[i] if i < len(lb) else None
                def side(e):
                    if not e:
                        return None
                    d_ = _blob_preview(blobs, e["hash"])
                    d_.update(section=e["section"], role=e["role"],
                              kind=e["kind"])
                    return d_
                out["detail"].append({"idx": i, "a": side(ea), "b": side(eb)})
        return JSONResponse(out)

    # --------------------------------------------------------------- blobs

    async def blob_get(request: Request):
        """Serves a stored payload. Images and audio keep their media type so
        the viewer can show and play them; anything else is served as opaque
        bytes. The media type was declared by whoever sent the request, and
        this page's origin holds the admin key: a captured text/html or SVG
        must never be something a browser would render here."""
        if (r := guard(request)):
            return r
        got = blobs.get(request.path_params["h"])
        if got is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        data, media = got
        if not _renderable(media):
            media = "application/octet-stream"
        return Response(data, media_type=media,
                        headers={"cache-control": "private, max-age=86400",
                                 "x-content-type-options": "nosniff"})

    # ---------------------------------------------------------------- stats

    def inflight_rows() -> list[dict]:
        """Requests in flight now, per key, named as the tables name keys."""
        out = []
        for kid, count in cfg["inflight_ref"]().items():
            if not count:
                continue
            found = rows("SELECT k.id, k.prefix AS key_prefix, k.label AS key_label,"
                         " u.name AS user_name FROM keys k JOIN users u ON u.id=k.user_id"
                         " WHERE k.id=?", (kid,))
            row = found[0] if found else {"id": kid}
            row["inflight"] = count
            out.append(row)
        return out

    async def stats(request: Request):
        if (r := guard(request)):
            return r
        since = time.time() - float(request.query_params.get("hours", 24)) * 3600
        per_key = rows(
            "SELECT k.id, k.prefix, k.label, u.name AS user_name,"
            " COUNT(*) reqs,"
            " COALESCE(SUM(r.input_tokens),0) in_tok,"
            " COALESCE(SUM(r.output_tokens),0) out_tok,"
            " COALESCE(SUM(r.cache_read_tokens),0) cached_tok,"
            " SUM(CASE WHEN r.denied IS NOT NULL THEN 1 ELSE 0 END) denied,"
            " SUM(CASE WHEN r.denied IS NULL AND r.status>=400 THEN 1 ELSE 0 END) errors,"
            " CAST(AVG(r.ttft_ms) AS INTEGER) avg_ttft"
            " FROM requests r JOIN keys k ON k.id=r.key_id"
            " JOIN users u ON u.id=k.user_id"
            " WHERE r.ts>? GROUP BY k.id ORDER BY in_tok DESC", (since,))
        # Notional cost under the saved pricing rules: what this traffic would
        # have cost on a metered API, each usage counter at its own rate.
        cost = costs_by("r.key_id", "r.ts>?", (since,))
        for row in per_key:
            seen = row["in_tok"] + row["cached_tok"]
            row["cache_hit_pct"] = round(row["cached_tok"] * 100 / seen, 1) if seen else None
            row["cost"] = cost.get(row["id"]) or _round_cost(None)
            row["cost_usd"] = round(row["cost"]["usd"], 4)
        totals = dict(conn.execute(
            "SELECT COUNT(*) reqs, COALESCE(SUM(input_tokens),0) in_tok,"
            " COALESCE(SUM(output_tokens),0) out_tok,"
            " COALESCE(SUM(cache_read_tokens),0) cached_tok"
            " FROM requests WHERE ts>?", (since,)).fetchone())
        totals["cost"] = costs_by("1", "r.ts>?", (since,)).get(1) or _round_cost(None)
        blob_stat = conn.execute(
            "SELECT COUNT(*) n, COALESCE(SUM(len),0) bytes FROM blobs").fetchone()
        return JSONResponse({
            "per_key": per_key, "totals": totals,
            "blobs": dict(blob_stat),
            "inflight": inflight_rows(),
        })

    # -------------------------------------------------------------- pricing

    async def pricing_get(request: Request):
        if (r := guard(request)):
            return r
        p = pricer()
        # Every model the log has seen, with the rule it falls under, so a
        # model left unpriced -- or priced by the catch-all by accident --
        # is visible before it skews a total.
        models = rows(
            "SELECT model, COUNT(*) AS reqs, MAX(ts) AS last_ts,"
            " COALESCE(SUM(input_tokens),0)+COALESCE(SUM(cache_read_tokens),0)"
            "  +COALESCE(SUM(cache_write_tokens),0)"
            "  +COALESCE(SUM(output_tokens),0) AS tokens"
            " FROM requests WHERE model IS NOT NULL"
            " GROUP BY model ORDER BY MAX(ts) DESC")
        for m in models:
            rule = p.rule_for(m["model"])
            m["rule_id"] = rule["id"] if rule else None
        return JSONResponse({"rules": p.rules,
                             "fresh_as_write": p.fresh_as_write,
                             "presets": PRESETS, "models": models})

    async def pricing_put(request: Request):
        """Replace the whole rule set at once, so the page saves one
        consistent state instead of a sequence of half-applied edits."""
        if (r := guard(request)):
            return r
        d = await request.json()
        clean = []
        try:
            for x in d.get("rules") or []:
                pattern = (x.get("pattern") or "").strip()
                if not pattern:
                    raise ValueError("every rule needs a model pattern")
                prices = [float(x.get(f) or 0) for f in PRICE_FIELDS]
                if any(v < 0 for v in prices):
                    raise ValueError("prices cannot be negative")
                clean.append((pattern, (x.get("label") or "").strip() or None,
                              *prices, int(x.get("priority") or 100)))
        except (TypeError, ValueError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("DELETE FROM pricing")
            conn.executemany(
                "INSERT INTO pricing(pattern,label,price_in,price_cache_read,"
                "price_cache_write,price_out,priority) VALUES(?,?,?,?,?,?,?)",
                clean)
            conn.execute(
                "INSERT INTO settings(key,value) VALUES('fresh_as_write',?)"
                " ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                ("1" if d.get("fresh_as_write") else "0",))
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        audit(request, "pricing_update", json.dumps(
            {"rules": clean, "fresh_as_write": bool(d.get("fresh_as_write"))}))
        return JSONResponse({"ok": True})

    async def audit_list(request: Request):
        if (r := guard(request)):
            return r
        return JSONResponse(rows("SELECT * FROM audit ORDER BY id DESC LIMIT 200"))

    def audit_as(actor: str, action: str, detail: str = "") -> None:
        conn.execute("INSERT INTO audit(ts,actor,action,detail) VALUES(?,?,?,?)",
                     (time.time(), actor, action, detail))

    maint = maintenance.Maintenance(conn, blobs, cfg["db_files"], audit_as)

    async def maintenance_get(request: Request):
        """Storage figures, the running or last job, and, with ?days=, what a
        prune would remove."""
        if (r := guard(request)):
            return r
        out = {"storage": maint.storage(), "job": maint.job}
        if request.query_params.get("days"):
            out["preview"] = maint.preview(float(request.query_params["days"]))
        return JSONResponse(out)

    async def maintenance_prune(request: Request):
        """Start a prune in the background; GET /api/maintenance follows it."""
        if (r := guard(request)):
            return r
        days = float((await request.json()).get("days", 30))
        if days < 0:
            return JSONResponse({"error": "days cannot be negative"}, status_code=400)
        actor = request.client.host if request.client else "?"
        if not maint.start_prune(days, actor):
            return JSONResponse({"error": "a maintenance job is already running"},
                                status_code=409)
        return JSONResponse({"ok": True}, status_code=202)

    async def maintenance_compact(request: Request):
        """One-off full VACUUM that also switches the database to returning
        space after each prune."""
        if (r := guard(request)):
            return r
        actor = request.client.host if request.client else "?"
        if not maint.start_compact(actor):
            return JSONResponse({"error": "a maintenance job is already running"},
                                status_code=409)
        return JSONResponse({"ok": True}, status_code=202)

    async def health(request: Request):
        return JSONResponse({"status": "ok"})

    return Starlette(routes=[
        Route("/", ui),
        Route("/health", health),
        Route("/api/users", users_list),
        Route("/api/users", users_create, methods=["POST"]),
        Route("/api/users/{uid:int}", users_update, methods=["PATCH"]),
        Route("/api/users/{uid:int}", users_delete, methods=["DELETE"]),
        Route("/api/keys", keys_list),
        Route("/api/keys", keys_create, methods=["POST"]),
        Route("/api/keys/{kid:int}", keys_update, methods=["PATCH"]),
        Route("/api/keys/{kid:int}/revoke", keys_revoke, methods=["POST"]),
        Route("/api/keys/{kid:int}", keys_delete, methods=["DELETE"]),
        Route("/api/requests", requests_list),
        Route("/api/filters", filter_options),
        Route("/api/requests/{rid:int}", request_detail),
        Route("/api/requests/{rid:int}/raw", request_raw),
        Route("/api/sessions", sessions_list),
        Route("/api/sessions/{sid}", session_view),
        Route("/api/diff", diff_requests),
        Route("/api/blob/{h}", blob_get),
        Route("/api/stats", stats),
        Route("/api/pricing", pricing_get),
        Route("/api/pricing", pricing_put, methods=["PUT"]),
        Route("/api/audit", audit_list),
        Route("/api/maintenance", maintenance_get),
        Route("/api/maintenance/prune", maintenance_prune, methods=["POST"]),
        Route("/api/maintenance/compact", maintenance_compact, methods=["POST"]),
    ])


def _renderable(media: str | None) -> bool:
    """Media types the viewer may hand to an <img> or <audio> element as they
    are. SVG is left out: it is an image that can carry script."""
    m = (media or "").split(";")[0].strip().lower()
    if m.startswith("image/"):
        return m != "image/svg+xml"
    return m.startswith("audio/")


# Responses that are a transcript rather than a model turn: the OpenAI
# transcription endpoint and the realtime relay (which logs plain text).
TRANSCRIPT_PATHS = ("/v1/audio/transcriptions", "/v1/realtime")


def _decode_response(payload: bytes, path: str = "") -> list[dict]:
    """Reassemble the model's turn(s). Never raises: a response that cannot be
    parsed is simply not rendered, and the raw payload stays one click away."""
    try:
        text = payload.decode("utf-8", "replace")
    except Exception:
        return []
    parts: list[dict] = []
    if path in TRANSCRIPT_PATHS:
        return _decode_transcript(text)

    def add(kind: str, chunk: str) -> None:
        if not chunk:
            return
        if parts and parts[-1]["kind"] == kind:
            parts[-1]["text"] += chunk
        else:
            parts.append({"kind": kind, "text": chunk})

    stripped = text.lstrip()
    try:
        if stripped.startswith("{"):
            obj = json.loads(stripped)
            # Anthropic body
            for b in obj.get("content") or []:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "text":
                    add("assistant", b.get("text") or "")
                elif b.get("type") == "thinking":
                    add("thinking", b.get("thinking") or "")
                elif b.get("type") in ("tool_use", "server_tool_use"):
                    add("tooluse", "%s(%s)" % (b.get("name"),
                                               json.dumps(b.get("input") or {})))
            # OpenAI body
            for ch in obj.get("choices") or []:
                m = (ch or {}).get("message") or {}
                add("thinking", m.get("reasoning_content") or "")
                add("assistant", m.get("content") or "")
                for tc in m.get("tool_calls") or []:
                    fn = (tc or {}).get("function") or {}
                    add("tooluse", "%s(%s)" % (fn.get("name"),
                                               fn.get("arguments") or ""))
            return parts

        for line in text.splitlines():
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if not body or body == "[DONE]":
                continue
            try:
                ev = json.loads(body)
            except ValueError:
                continue
            # Responses API: the kind is in `type` and `delta` is a plain
            # string, where the other two transports put an object there.
            et = ev.get("type") or ""
            if et.startswith("response.") and isinstance(ev.get("delta"), str):
                if "output_text" in et:
                    add("assistant", ev["delta"])
                elif "reasoning" in et:
                    add("thinking", ev["delta"])
                elif "function_call_arguments" in et:
                    add("tooluse", ev["delta"])
                continue
            if et == "response.output_item.added":
                it = ev.get("item") or {}
                if it.get("type") == "function_call":
                    add("tooluse", "%s(" % it.get("name"))
                continue

            # Anthropic stream
            d = ev.get("delta")
            if isinstance(d, dict):
                if d.get("type") == "text_delta":
                    add("assistant", d.get("text") or "")
                elif d.get("type") == "thinking_delta":
                    add("thinking", d.get("thinking") or "")
                elif d.get("type") == "input_json_delta":
                    add("tooluse", d.get("partial_json") or "")
                else:
                    # OpenAI stream puts the text straight on delta.
                    add("thinking", d.get("reasoning_content") or "")
                    if isinstance(d.get("content"), str):
                        add("assistant", d["content"])
                    for tc in d.get("tool_calls") or []:
                        fn = (tc or {}).get("function") or {}
                        add("tooluse", (fn.get("name") or "")
                            + (fn.get("arguments") or ""))
            cb = ev.get("content_block")
            if isinstance(cb, dict):
                if cb.get("type") in ("tool_use", "server_tool_use"):
                    add("tooluse", "%s " % cb.get("name"))
                add("assistant", cb.get("text") or "")
                add("thinking", cb.get("thinking") or "")
            for ch in ev.get("choices") or []:
                dd = (ch or {}).get("delta")
                if isinstance(dd, dict):
                    add("thinking", dd.get("reasoning_content") or "")
                    if isinstance(dd.get("content"), str):
                        add("assistant", dd["content"])
                    for tc in dd.get("tool_calls") or []:
                        fn = (tc or {}).get("function") or {}
                        add("tooluse", (fn.get("name") or "")
                            + (fn.get("arguments") or ""))
    except Exception:
        return parts
    return parts


def _decode_transcript(text: str) -> list[dict]:
    """json / verbose_json carry `text`; a stream carries transcript.text.delta
    events; text, srt and vtt (and the realtime log) are the transcript."""
    stripped = text.lstrip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj.get("text"), str):
                return [{"kind": "assistant", "text": obj["text"]}]
        except ValueError:
            pass
        return []
    if stripped.startswith(("data:", "event:")):
        deltas, done = [], None
        for line in text.splitlines():
            if not line.startswith("data:"):
                continue
            try:
                ev = json.loads(line[5:].strip())
            except ValueError:
                continue
            if ev.get("type") == "transcript.text.delta":
                deltas.append(ev.get("delta") or "")
            elif ev.get("type") == "transcript.text.done":
                done = ev.get("text")
        out = done if done is not None else "".join(deltas)
        return [{"kind": "assistant", "text": out}] if out else []
    return [{"kind": "assistant", "text": text}] if stripped else []


def _media_refs(node, out=None):
    """Collect every {"$blob": hash} the UI should render as a resource."""
    if out is None:
        out = []
    if isinstance(node, dict):
        # A data-URL payload is stored as {"$blob", "$prefix"} so the original
        # string can be rebuilt, so the reference is not always a lone key --
        # matching only {"$blob"} left OpenAI image_url parts unrendered.
        if isinstance(node.get("$blob"), str):
            out.append(node["$blob"])
        else:
            for v in node.values():
                _media_refs(v, out)
    elif isinstance(node, list):
        for v in node:
            _media_refs(v, out)
    return out


def _preview(parsed, limit=600):
    if isinstance(parsed, dict):
        for field in ("text", "thinking", "content"):
            v = parsed.get(field)
            if isinstance(v, str):
                return v[:limit]
        return json.dumps(parsed, ensure_ascii=False)[:limit]
    if isinstance(parsed, str):
        return parsed[:limit]
    return json.dumps(parsed, ensure_ascii=False)[:limit]


def _blob_preview(blobs, h):
    got = blobs.get(h)
    if got is None:
        return {"hash": h, "preview": None}
    try:
        parsed = json.loads(got[0])
    except ValueError:
        parsed = got[0].decode("utf-8", "replace")
    return {"hash": h, "preview": _preview(parsed), "media": _media_refs(parsed)}
