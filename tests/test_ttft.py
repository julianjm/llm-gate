"""TTFT is the first generated output, not the first bytes of the stream: the
engine opens it at once and sends keep-alives while it reads the prompt."""
import asyncio
import json
import os
import tempfile
import time
import unittest

import httpx

import gateway
import store

PREFILL_S = 0.3


def data(obj) -> bytes:
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


def chat(**delta) -> bytes:
    return data({"object": "chat.completion.chunk",
                 "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})


# What Basalt sends before the first token.
ROLE = chat(role="assistant", content="")
KEEPALIVE = b": keep-alive\n\n"


class FirstToken(unittest.TestCase):
    def assert_first(self, before, event):
        """`before` carries no output, and `event` is what does."""
        probe = gateway.FirstToken()
        for chunk in before:
            self.assertFalse(probe.feed(chunk), chunk)
        self.assertTrue(probe.feed(event), event)
        self.assertTrue(probe.feed(KEEPALIVE))

    def test_chat_completions(self):
        call = {"index": 0, "id": "c1", "function": {"name": "ls", "arguments": ""}}
        for delta in ({"content": "Hi"}, {"reasoning_content": "Hm"},
                      {"reasoning": "Hm"}, {"tool_calls": [call]}):
            with self.subTest(delta=delta):
                self.assert_first([ROLE, KEEPALIVE], chat(**delta))

    def test_plain_completions(self):
        self.assert_first([data({"choices": [{"index": 0, "text": ""}]})],
                          data({"choices": [{"index": 0, "text": "Hi"}]}))

    def test_messages(self):
        def start(block):
            return data({"type": "content_block_start", "index": 0, "content_block": block})

        def delta(d):
            return data({"type": "content_block_delta", "index": 0, "delta": d})
        opening = [b"event: message_start\n",
                   data({"type": "message_start", "message": {"content": []}}),
                   data({"type": "ping"})]
        self.assert_first(opening + [start({"type": "text", "text": ""})],
                          delta({"type": "text_delta", "text": "Hi"}))
        self.assert_first(opening + [start({"type": "thinking", "thinking": ""})],
                          delta({"type": "thinking_delta", "thinking": "Hm"}))
        self.assert_first(opening, start({"type": "tool_use", "name": "ls", "input": {}}))

    def test_responses(self):
        self.assert_first(
            [data({"type": "response.created", "response": {}}),
             data({"type": "response.output_item.added", "item": {}})],
            data({"type": "response.output_text.delta", "delta": "Hi"}))

    def test_event_split_across_chunks(self):
        event = chat(content="Hi")
        probe = gateway.FirstToken()
        self.assertFalse(probe.feed(ROLE + event[:20]))
        self.assertFalse(probe.feed(event[20:-2]))
        self.assertTrue(probe.feed(event[-2:]))

    def test_stream_without_output(self):
        probe = gateway.FirstToken()
        for chunk in (ROLE, data({"choices": [], "usage": {"prompt_tokens": 1}}),
                      data({"error": {"message": "boom"}}), data(["odd"]),
                      b"data: {broken\n\n", b"data: [DONE]\n\n"):
            self.assertFalse(probe.feed(chunk), chunk)


class SlowStream(httpx.AsyncByteStream):
    """Yields chunks; a number is a pause in seconds."""

    def __init__(self, steps):
        self.steps = steps

    async def __aiter__(self):
        for step in self.steps:
            if isinstance(step, bytes):
                yield step
            else:
                await asyncio.sleep(step)


class Logged(unittest.TestCase):
    def ask(self, steps, ctype="text/event-stream"):
        """Send one request through the whole gateway. Returns the body the
        client got and the logged row."""
        with tempfile.TemporaryDirectory() as d:
            conn = store.connect(d)
            self.addCleanup(conn.close)
            full, prefix, digest = gateway.new_key()
            conn.execute("INSERT INTO users(id,name,created_at) VALUES(1,'u',?)",
                         (time.time(),))
            conn.execute("INSERT INTO keys(user_id,prefix,key_hash,created_at)"
                         " VALUES(1,?,?,?)", (prefix, digest, time.time()))
            gw = gateway.Gateway(conn, store.BlobStore(conn, os.path.join(d, "blobs")), {
                "engine_base": "http://engine", "trusted_proxies": [],
                "max_body": 1 << 20, "max_capture": 1 << 20,
                "inject_stream_usage": False, "safeguards_classifier": False,
                "safeguards_timeout": 1.0})
            app = gateway.Starlette(routes=[
                gateway.Route("/{path:path}", gw.handle, methods=["POST"])])

            async def go():
                await gw.client.aclose()
                gw.client = httpx.AsyncClient(transport=httpx.MockTransport(
                    lambda request: httpx.Response(
                        200, headers={"content-type": ctype}, stream=SlowStream(steps))))
                async with gw.client, httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app), base_url="http://gate") as client:
                    return await client.post(
                        "/v1/chat/completions", headers={"authorization": f"Bearer {full}"},
                        json={"model": "m", "stream": True, "messages": []})
            reply = asyncio.run(go())
            self.assertEqual(reply.status_code, 200)
            row = conn.execute("SELECT ttft_ms,total_ms FROM requests").fetchone()
            return reply.content, dict(row)

    def test_prefill_counts(self):
        events = [ROLE, KEEPALIVE, chat(content="Hi"), b"data: [DONE]\n\n"]
        body, row = self.ask([events[0], events[1], PREFILL_S, events[2], events[3]])
        self.assertEqual(body, b"".join(events))
        self.assertGreaterEqual(row["ttft_ms"], PREFILL_S * 1000 * 0.9)
        self.assertLessEqual(row["ttft_ms"], row["total_ms"])

    def test_no_output_leaves_ttft_empty(self):
        _, row = self.ask([ROLE, b"data: [DONE]\n\n"])
        self.assertIsNone(row["ttft_ms"])

    def test_json_reply_is_timed_by_its_first_bytes(self):
        _, row = self.ask([b'{"choices": ', PREFILL_S, b"[]}"], "application/json")
        self.assertLess(row["ttft_ms"], PREFILL_S * 1000 * 0.9)


if __name__ == "__main__":
    unittest.main()
