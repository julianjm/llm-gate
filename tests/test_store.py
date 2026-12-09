"""gate.db / log.db layout, binary hashes, and the migration from proxy.db."""
import hashlib
import os
import sqlite3
import tempfile
import unittest

import store

LEGACY = """
CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, email TEXT,
  note TEXT, created_at REAL NOT NULL, disabled INTEGER NOT NULL DEFAULT 0);
CREATE TABLE keys (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, label TEXT,
  prefix TEXT NOT NULL, key_hash TEXT NOT NULL UNIQUE, created_at REAL NOT NULL,
  last_used REAL, expires_at REAL, revoked_at REAL, max_concurrency INTEGER,
  max_rpm INTEGER, max_input_tokens_day INTEGER, max_output_tokens_day INTEGER,
  max_prompt_tokens INTEGER, allowed_models TEXT,
  capture_bodies INTEGER NOT NULL DEFAULT 1);
CREATE TABLE requests (id INTEGER PRIMARY KEY, ts REAL NOT NULL, key_id INTEGER,
  user_id INTEGER, path TEXT, skeleton_hash TEXT, response_hash TEXT);
CREATE TABLE request_blocks (req_id INTEGER NOT NULL, idx INTEGER NOT NULL,
  section TEXT NOT NULL, role TEXT, kind TEXT, hash TEXT NOT NULL, prompt_hash TEXT,
  PRIMARY KEY (req_id, idx));
CREATE TABLE blobs (hash TEXT PRIMARY KEY, media_type TEXT NOT NULL, len INTEGER NOT NULL,
  first_seen REAL NOT NULL, inline BLOB);
CREATE TABLE pricing (id INTEGER PRIMARY KEY, pattern TEXT NOT NULL, label TEXT,
  price_in REAL NOT NULL, price_cache_read REAL NOT NULL, price_cache_write REAL NOT NULL,
  price_out REAL NOT NULL, priority INTEGER NOT NULL DEFAULT 100);
CREATE TABLE blob_refs (parent TEXT NOT NULL, child TEXT NOT NULL, PRIMARY KEY (parent, child));
CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE audit (id INTEGER PRIMARY KEY, ts REAL NOT NULL, actor TEXT,
  action TEXT NOT NULL, detail TEXT);
"""

H1 = hashlib.sha256(b"one").hexdigest()
H2 = hashlib.sha256(b"two").hexdigest()


class Migration(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        old = sqlite3.connect(os.path.join(self.dir, "proxy.db"))
        old.executescript(LEGACY)
        old.execute("INSERT INTO users VALUES(1,'ana',NULL,NULL,1,0)")
        old.execute("INSERT INTO keys(id,user_id,prefix,key_hash,created_at,max_prompt_tokens)"
                    " VALUES(1,1,'sk-x','h',1,5)")
        old.execute("INSERT INTO requests(id,ts,key_id,user_id,path,skeleton_hash)"
                    " VALUES(1,1,1,1,'/v1/messages',?)", (H1,))
        old.execute("INSERT INTO request_blocks VALUES(1,0,'system',NULL,'text',?,?)", (H1, H1))
        old.execute("INSERT INTO request_blocks VALUES(1,1,'messages','user','text',?,?)", (H1, H2))
        old.execute("INSERT INTO blobs VALUES(?,'application/json',3,1,'one')", (H1,))
        old.execute("INSERT INTO blob_refs VALUES(?,?)", (H1, H2))
        old.execute("INSERT INTO settings VALUES('fresh_as_write','1')")
        old.commit()
        old.close()

    def test_split_and_convert(self):
        conn = store.connect(self.dir)
        names = set(os.listdir(self.dir))
        self.assertIn("gate.db", names)
        self.assertIn("log.db", names)
        self.assertIn("proxy.db.migrated", names)
        self.assertNotIn("proxy.db", names)
        # Administrative rows went to gate.db, dropped columns are gone.
        self.assertEqual(conn.execute("SELECT name FROM main.users").fetchone()[0], "ana")
        cols = {r[1] for r in conn.execute("PRAGMA main.table_info(keys)")}
        self.assertNotIn("max_prompt_tokens", cols)
        self.assertEqual(conn.execute("SELECT value FROM main.settings").fetchone()[0], "1")
        # Hashes are 32 bytes; prompt_hash is NULL where it equalled hash.
        rows = conn.execute("SELECT hash, prompt_hash FROM log.request_blocks ORDER BY idx").fetchall()
        self.assertEqual(rows[0][0], bytes.fromhex(H1))
        self.assertIsNone(rows[0][1])
        self.assertEqual(rows[1][1], bytes.fromhex(H2))
        self.assertEqual(conn.execute("SELECT child FROM blob_refs").fetchone()[0],
                         bytes.fromhex(H2))
        # The blob store answers hex lookups against the converted table.
        blobs = store.BlobStore(conn, os.path.join(self.dir, "blobs"))
        self.assertEqual(blobs.get(H1), (b"one", "application/json"))
        self.assertEqual(conn.execute("PRAGMA log.auto_vacuum").fetchone()[0], 2)

    def test_second_start_does_not_migrate_again(self):
        store.connect(self.dir).close()
        conn = store.connect(self.dir)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0], 1)


class FreshInstall(unittest.TestCase):
    def test_blobs_and_blocks(self):
        d = tempfile.mkdtemp()
        conn = store.connect(d)
        blobs = store.BlobStore(conn, os.path.join(d, "blobs"))
        small = blobs.put(b"x" * 10, "text/plain")
        big = blobs.put(b"y" * (store.INLINE_MAX + 1), "audio/wav")
        self.assertEqual(blobs.get(small)[0], b"x" * 10)
        self.assertEqual(blobs.get(big)[1], "audio/wav")
        self.assertTrue(os.path.exists(blobs._path(big)))
        self.assertIsNone(blobs.get("not-a-hash"))
        self.assertIsNone(blobs.get("../" * 30))
        conn.execute("INSERT INTO requests(id,ts) VALUES(1,1)")
        store.record_blocks(conn, 1, [("messages", "user", "text", small, small),
                                      ("messages", "user", "text", big, small)])
        got = conn.execute("SELECT prompt_hash FROM request_blocks ORDER BY idx").fetchall()
        self.assertIsNone(got[0][0])
        self.assertEqual(got[1][0], bytes.fromhex(small))
        blobs.delete(big)
        self.assertFalse(os.path.exists(blobs._path(big)))
        self.assertIsNone(blobs.get(big))


class Prune(unittest.TestCase):
    def test_space_is_returned_and_counted(self):
        import asyncio
        import maintenance
        d = tempfile.mkdtemp()
        conn = store.connect(d)
        blobs = store.BlobStore(conn, os.path.join(d, "blobs"))
        for i in range(300):
            h = blobs.put(os.urandom(20000), "application/octet-stream")
            conn.execute("INSERT INTO requests(id,ts) VALUES(?,1)", (i + 1,))
            store.record_blocks(conn, i + 1, [("messages", "user", "text", h, h)])
        page = conn.execute("PRAGMA log.page_size").fetchone()[0]
        before = conn.execute("PRAGMA log.page_count").fetchone()[0]
        m = maintenance.Maintenance(conn, blobs, store.paths(d), lambda *a: None)

        async def run():
            m.start_prune(0, "test")
            await m._task
        asyncio.run(run())
        job = m.job
        self.assertIsNone(job["error"])
        self.assertEqual(job["requests_deleted"], 300)
        self.assertEqual(job["blobs_deleted"], 300)
        after = conn.execute("PRAGMA log.page_count").fetchone()[0]
        self.assertEqual(conn.execute("PRAGMA log.freelist_count").fetchone()[0], 0)
        # What the job reports is what the file actually lost.
        self.assertEqual(job["bytes_returned"], (before - after) * page)
        self.assertGreater(job["bytes_returned"], 5_000_000)


if __name__ == "__main__":
    unittest.main()


class IdsNeverReused(unittest.TestCase):
    def _add_key(self, conn, uid=1):
        return conn.execute(
            "INSERT INTO keys(user_id,prefix,key_hash,created_at) VALUES(?,?,?,1)",
            (uid, "sk-x", os.urandom(8).hex())).lastrowid

    def test_fresh_install(self):
        conn = store.connect(tempfile.mkdtemp())
        conn.execute("INSERT INTO users(name,created_at) VALUES('ana',1)")
        k = self._add_key(conn)
        conn.execute("DELETE FROM keys WHERE id=?", (k,))
        self.assertEqual(self._add_key(conn), k + 1)

    def test_old_database_is_upgraded_and_seeded_from_the_log(self):
        d = tempfile.mkdtemp()
        conn = store.connect(d)
        # Turn the tables back into what earlier versions created.
        conn.execute("PRAGMA foreign_keys=OFF")
        for t in ("keys", "users"):
            sql = conn.execute("SELECT sql FROM main.sqlite_master WHERE name=?",
                               (t,)).fetchone()[0]
            conn.execute(f"DROP TABLE main.{t}")
            conn.execute(sql.replace("AUTOINCREMENT", ""))
        conn.execute("DELETE FROM main.sqlite_sequence")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("INSERT INTO users(id,name,created_at) VALUES(1,'ana',1)")
        conn.execute("INSERT INTO keys(id,user_id,prefix,key_hash,created_at)"
                     " VALUES(3,1,'sk-a','a',1)")
        # Key 5 and user 2 were deleted; only the log remembers them.
        conn.execute("INSERT INTO requests(ts,key_id,user_id) VALUES(1,5,2)")
        conn.close()

        conn = store.connect(d)
        for t in ("users", "keys"):
            sql = conn.execute("SELECT sql FROM main.sqlite_master WHERE name=?",
                               (t,)).fetchone()[0]
            self.assertIn("AUTOINCREMENT", sql)
        self.assertEqual(conn.execute("SELECT prefix FROM keys WHERE id=3").fetchone()[0],
                         "sk-a")
        self.assertEqual(self._add_key(conn), 6)
        self.assertEqual(conn.execute("INSERT INTO users(name,created_at) VALUES('bo',1)")
                         .lastrowid, 3)
        # Foreign keys are back on and the cascade still works.
        self.assertEqual(conn.execute("PRAGMA foreign_keys").fetchone()[0], 1)
        conn.execute("DELETE FROM users WHERE id=1")
        self.assertIsNone(conn.execute("SELECT 1 FROM keys WHERE id=3").fetchone())

    def test_legacy_migration_seeds_from_the_log(self):
        d = tempfile.mkdtemp()
        old = sqlite3.connect(os.path.join(d, "proxy.db"))
        old.executescript(LEGACY)
        old.execute("INSERT INTO users VALUES(1,'ana',NULL,NULL,1,0)")
        old.execute("INSERT INTO requests(id,ts,key_id,user_id) VALUES(1,1,9,1)")
        old.commit()
        old.close()
        conn = store.connect(d)
        self.assertEqual(self._add_key(conn), 10)
