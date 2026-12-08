"""Pruning and compaction of the log, run in the background.

The management plane shares its process, event loop and SQLite connection
with the gateway, so nothing here may hold the loop for long: a prune that
deletes a month of requests in one statement stops every request in flight
until it finishes. Work is therefore split into short batches with the loop
yielded between them, and the one slow read (finding unreferenced blobs) runs
in a thread on its own read-only connection.

Space: SQLite keeps freed pages inside the file. A database created with
auto_vacuum=INCREMENTAL hands them back to the filesystem a few megabytes at
a time after each prune. One created before that setting existed needs a
single full VACUUM to switch (compact()), which blocks writes while it runs.
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
import time

# Each batch aims at this much time on the event loop, then pauses for
# PAUSE_S so requests waiting on the gateway get through. Batch sizes adapt:
# a request carries anywhere from one to hundreds of blocks, so a fixed count
# is either too slow or far too timid.
SLICE_S = 0.05
PAUSE_S = 0.01
VACUUM_PAGES = 512


class Batcher:
    """Batch size that keeps each batch near SLICE_S."""

    def __init__(self, start: int, lo: int, hi: int):
        self.size, self.lo, self.hi = start, lo, hi

    def took(self, seconds: float) -> None:
        if seconds > SLICE_S * 2:
            self.size = max(self.lo, self.size // 2)
        elif seconds < SLICE_S / 2:
            self.size = min(self.hi, self.size * 2)

# Everything a remaining request still points at: its blocks, its skeleton,
# its response, and the children (images, uploaded files) of any of those.
# Blob hashes are stored as raw bytes; the two on requests are hex text.
LIVE = ("SELECT hash FROM request_blocks"
        " UNION SELECT unhex(skeleton_hash) FROM requests WHERE skeleton_hash IS NOT NULL"
        " UNION SELECT unhex(response_hash) FROM requests WHERE response_hash IS NOT NULL")
ORPHANS = (f"SELECT hash, len, inline IS NULL AS on_disk FROM blobs"
           f" WHERE hash NOT IN ({LIVE})"
           f" AND hash NOT IN (SELECT child FROM blob_refs WHERE parent IN ({LIVE}))")


class Maintenance:
    def __init__(self, conn: sqlite3.Connection, blobs, files: dict, audit):
        self.conn = conn
        self.blobs = blobs
        self.files = files
        self.db_path = files["log"]
        self.audit = audit
        self.job: dict | None = None
        self._task: asyncio.Task | None = None

    # ------------------------------------------------------------- reading

    def storage(self) -> dict:
        c = self.conn
        page = c.execute("PRAGMA log.page_size").fetchone()[0]
        pages = c.execute("PRAGMA log.page_count").fetchone()[0]
        free = c.execute("PRAGMA log.freelist_count").fetchone()[0]
        mode = c.execute("PRAGMA log.auto_vacuum").fetchone()[0]
        b = c.execute(
            "SELECT COUNT(*) n,"
            " COALESCE(SUM(CASE WHEN inline IS NULL THEN len END),0) disk,"
            " COALESCE(SUM(CASE WHEN inline IS NOT NULL THEN len END),0) inl"
            " FROM blobs").fetchone()
        r = c.execute("SELECT COUNT(*) n, MIN(ts) oldest FROM requests").fetchone()
        wal = self.db_path + "-wal"
        gate_page = c.execute("PRAGMA main.page_size").fetchone()[0]
        gate_pages = c.execute("PRAGMA main.page_count").fetchone()[0]
        return {
            "gate_bytes": gate_page * gate_pages,
            "db_bytes": page * pages,
            "free_bytes": page * free,
            "wal_bytes": os.path.getsize(wal) if os.path.exists(wal) else 0,
            "incremental": mode == 2,
            "blobs": b["n"], "blob_disk_bytes": b["disk"], "blob_inline_bytes": b["inl"],
            "requests": r["n"], "oldest_ts": r["oldest"],
        }

    def preview(self, days: float) -> dict:
        cutoff = time.time() - days * 86400
        r = self.conn.execute(
            "SELECT COUNT(*) n, MIN(ts) oldest, MAX(ts) newest FROM requests WHERE ts<?",
            (cutoff,)).fetchone()
        return {"requests": r["n"], "oldest_ts": r["oldest"], "newest_ts": r["newest"],
                "cutoff_ts": cutoff}

    # ------------------------------------------------------------- running

    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def start_prune(self, days: float, actor: str) -> bool:
        if self.running():
            return False
        self._task = asyncio.create_task(self._guard(self._prune(days, actor)))
        return True

    def start_compact(self, actor: str) -> bool:
        if self.running():
            return False
        self._task = asyncio.create_task(self._guard(self._compact(actor)))
        return True

    async def _guard(self, coro):
        try:
            await coro
        except Exception as exc:  # surfaced in the UI rather than lost in a task
            if self.job is not None:
                self.job["error"] = repr(exc)
        finally:
            if self.job is not None:
                self.job["running"] = False
                self.job["finished_ts"] = time.time()

    def _new_job(self, kind: str, **extra) -> dict:
        self.job = {"kind": kind, "running": True, "phase": "starting",
                    "started_ts": time.time(), "finished_ts": None, "error": None,
                    **extra}
        return self.job

    async def _prune(self, days: float, actor: str) -> None:
        cutoff = time.time() - days * 86400
        total = self.conn.execute("SELECT COUNT(*) FROM requests WHERE ts<?",
                                  (cutoff,)).fetchone()[0]
        job = self._new_job("prune", days=days, requests_total=total,
                            requests_deleted=0, blobs_total=None, blobs_deleted=0,
                            bytes_freed=0, bytes_returned=0)

        # 1. Requests, a batch at a time; their blocks go with them (cascade).
        job["phase"] = "requests"
        sizer = Batcher(10, 1, 1000)
        while True:
            t0 = time.perf_counter()
            ids = [r[0] for r in self.conn.execute(
                "SELECT id FROM requests WHERE ts<? ORDER BY id LIMIT ?",
                (cutoff, sizer.size))]
            if not ids:
                break
            marks = ",".join("?" * len(ids))
            self.conn.execute("BEGIN")
            try:
                self.conn.execute(f"DELETE FROM requests WHERE id IN ({marks})", ids)
                self.conn.execute("COMMIT")
            except Exception:
                self.conn.execute("ROLLBACK")
                raise
            job["requests_deleted"] += len(ids)
            sizer.took(time.perf_counter() - t0)
            await asyncio.sleep(PAUSE_S)

        # 2. Blobs nothing points at any more, found off the event loop. A
        #    request that arrives meanwhile can reuse one of them (blobs are
        #    deduplicated), so each batch is checked again against the
        #    requests logged since the scan began.
        job["phase"] = "scanning"
        watermark = self.conn.execute("SELECT COALESCE(MAX(id),0) FROM requests").fetchone()[0]
        orphans = await asyncio.to_thread(self._scan_orphans)
        job["blobs_total"] = len(orphans)

        job["phase"] = "blobs"
        sizer = Batcher(50, 10, 2000)
        i = 0
        while i < len(orphans):
            t0 = time.perf_counter()
            batch = orphans[i:i + sizer.size]
            i += len(batch)
            keep = self._referenced_since(watermark)
            batch = [o for o in batch if o[0] not in keep]
            if batch:
                for h, _, on_disk in batch:
                    if on_disk:
                        try:
                            os.unlink(self.blobs._path(h.hex()))
                        except FileNotFoundError:
                            pass
                hashes = [o[0] for o in batch]
                marks = ",".join("?" * len(hashes))
                self.conn.execute("BEGIN")
                try:
                    self.conn.execute(f"DELETE FROM blobs WHERE hash IN ({marks})", hashes)
                    self.conn.execute(f"DELETE FROM blob_refs WHERE parent IN ({marks})", hashes)
                    self.conn.execute("COMMIT")
                except Exception:
                    self.conn.execute("ROLLBACK")
                    raise
                job["blobs_deleted"] += len(batch)
                job["bytes_freed"] += sum(o[1] for o in batch)
            sizer.took(time.perf_counter() - t0)
            await asyncio.sleep(PAUSE_S)

        # 3. Hand the freed pages back to the filesystem, when the database
        #    allows it without a full VACUUM.
        if self.conn.execute("PRAGMA log.auto_vacuum").fetchone()[0] == 2:
            job["phase"] = "returning space"
            page = self.conn.execute("PRAGMA log.page_size").fetchone()[0]
            free = self.conn.execute("PRAGMA log.freelist_count").fetchone()[0]
            pages = self.conn.execute("PRAGMA log.page_count").fetchone()[0]
            while free:
                # The pragma frees one page per step of the statement, so it
                # must be run to completion, not just started.
                self.conn.execute(
                    f"PRAGMA log.incremental_vacuum({min(free, VACUUM_PAGES)})").fetchall()
                now = self.conn.execute("PRAGMA log.freelist_count").fetchone()[0]
                if now >= free:  # no progress: never spin
                    break
                # Counted from the file itself: the bookkeeping pages that
                # incremental vacuum also drops are space returned too.
                left = self.conn.execute("PRAGMA log.page_count").fetchone()[0]
                job["bytes_returned"] += (pages - left) * page
                free, pages = now, left
                await asyncio.sleep(PAUSE_S)

        job["phase"] = "done"
        self.audit(actor, "prune",
                   f"older than {days:g} days: {job['requests_deleted']} requests,"
                   f" {job['blobs_deleted']} blobs")

    def _scan_orphans(self) -> list[tuple[str, int, int]]:
        ro = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=30)
        try:
            return [tuple(r) for r in ro.execute(ORPHANS)]
        finally:
            ro.close()

    def _referenced_since(self, watermark: int) -> set[str]:
        """Blobs referenced by requests logged after `watermark`."""
        return {r[0] for r in self.conn.execute(
            "SELECT hash FROM request_blocks WHERE req_id>:w"
            " UNION SELECT unhex(skeleton_hash) FROM requests WHERE id>:w"
            " UNION SELECT unhex(response_hash) FROM requests WHERE id>:w"
            " UNION SELECT child FROM blob_refs WHERE parent IN ("
            "   SELECT hash FROM request_blocks WHERE req_id>:w"
            "   UNION SELECT unhex(skeleton_hash) FROM requests WHERE id>:w)",
            {"w": watermark}) if r[0]}

    async def _compact(self, actor: str) -> None:
        before = self.storage()["db_bytes"]
        job = self._new_job("compact", db_bytes_before=before, db_bytes_after=None)
        job["phase"] = "vacuum"
        await asyncio.to_thread(self._vacuum)
        job["db_bytes_after"] = self.storage()["db_bytes"]
        job["phase"] = "done"
        self.audit(actor, "compact",
                   f"{before} -> {job['db_bytes_after']} bytes")

    def _vacuum(self) -> None:
        # Its own connection: VACUUM cannot run inside the shared one while
        # the gateway may be using it, and in a thread it leaves the loop
        # free. Writers wait on the busy timeout until it finishes.
        c = sqlite3.connect(self.db_path, timeout=600, isolation_level=None)
        try:
            c.execute("PRAGMA auto_vacuum=INCREMENTAL")
            c.execute("VACUUM")
        finally:
            c.close()
