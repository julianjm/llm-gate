"""Optional upstream keys: each upstream gets its own key or none at all, and
never the client's."""
import asyncio
import os
import tempfile
import time
import unittest
from unittest import mock

import httpx

import gateway
import store

CLIENT_KEY = "sk-gate-client"


def make_gateway(**cfg):
    """A gateway on mock upstreams, and the list of requests they received."""
    d = tempfile.mkdtemp()
    conn = store.connect(d)
    conn.execute("INSERT INTO users(id,name,created_at) VALUES(1,'ana',1)")
    conn.execute("INSERT INTO keys(user_id,prefix,key_hash,created_at) VALUES(1,'sk',?,1)",
                 (gateway.sha256_hex(CLIENT_KEY),))
    base = {"engine_base": "http://engine", "agentic_base": None,
            "stt_base": None, "tts_base": None, "trusted_proxies": [],
            "max_body": 1 << 20, "max_capture": 1 << 20,
            "inject_stream_usage": False, "safeguards_classifier": False}
    base.update(cfg)
    gw = gateway.Gateway(conn, store.BlobStore(conn, os.path.join(d, "blobs")), base)
    seen = []

    def upstream(request):
        seen.append(request)
        # A stream, not json=: the gateway reads the raw body as it arrives.
        async def body():
            yield b'{"data":[{"id":"m"}]}'
        return httpx.Response(200, content=body())
    gw.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    return gw, seen


class UpstreamAuth(unittest.TestCase):
    def send(self, gw, seen, method, path):
        from starlette.applications import Starlette
        from starlette.routing import Route
        app = Starlette(routes=[Route("/{p:path}", gw.handle, methods=["GET", "POST"])])

        async def run():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app),
                                         base_url="http://gate") as c:
                return await c.request(
                    method, path, json={"model": "m"} if method == "POST" else None,
                    headers={"authorization": f"Bearer {CLIENT_KEY}",
                             "x-api-key": CLIENT_KEY})
        seen.clear()
        self.assertEqual(asyncio.run(run()).status_code, 200)
        self.assertEqual(len(seen), 1)
        self.assertNotIn("x-api-key", seen[0].headers)
        return seen[0].url.host, seen[0].headers.get("authorization")

    def test_no_keys_means_no_auth(self):
        gw, seen = make_gateway()
        for method, path in (("POST", "/v1/chat/completions"), ("POST", "/v1/messages"),
                             ("GET", "/v1/models")):
            self.assertEqual(self.send(gw, seen, method, path), ("engine", None))

    def test_each_upstream_gets_only_its_own_key(self):
        gw, seen = make_gateway(agentic_base="http://agentic", tts_base="http://tts",
                                engine_api_key="E", agentic_api_key="A")
        self.assertEqual(self.send(gw, seen, "POST", "/v1/chat/completions"),
                         ("engine", "Bearer E"))
        self.assertEqual(self.send(gw, seen, "POST", "/v1/messages"),
                         ("agentic", "Bearer A"))
        self.assertEqual(self.send(gw, seen, "POST", "/v1/audio/speech"), ("tts", None))
        self.assertEqual(self.send(gw, seen, "GET", "/v1/audio/voices"), ("tts", None))

    def test_messages_use_the_engine_key_without_an_agentic_upstream(self):
        gw, seen = make_gateway(engine_api_key="E", agentic_api_key="A")
        self.assertEqual(self.send(gw, seen, "POST", "/v1/messages"),
                         ("engine", "Bearer E"))

    def test_model_list_with_aliases_and_classifier(self):
        gw, seen = make_gateway(engine_api_key="E", model_aliases=["current"])
        self.assertEqual(self.send(gw, seen, "GET", "/v1/models"), ("engine", "Bearer E"))
        seen.clear()
        asyncio.run(gw._classifier_post({"model": "m"}))
        self.assertEqual(seen[0].headers["authorization"], "Bearer E")

    def test_realtime(self):
        for token, expected in (("S", {"authorization": "Bearer S"}), (None, {})):
            gw, _ = make_gateway(stt_base="http://stt", stt_api_key=token)
            ws = mock.AsyncMock()
            ws.url.path, ws.url.query, ws.headers = "/v1/realtime", "", {}
            key = gw.lookup(CLIENT_KEY)[0]
            # Refusing the connection is enough: only the handshake matters.
            with mock.patch.object(gateway, "ws_connect",
                                   side_effect=OSError("refused")) as connect:
                asyncio.run(gw._relay_realtime(ws, key, [], None, time.perf_counter(),
                                               lambda **kw: 1))
            self.assertEqual(connect.call_args.kwargs["additional_headers"], expected)
