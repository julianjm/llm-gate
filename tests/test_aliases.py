"""Model aliases: /v1/models lists the real name first plus the aliases, and a
request naming an alias reaches the engine with the served name."""
import asyncio
import json
import unittest

import httpx

import gateway


class FakeEngine:
    def __init__(self, name="model-a"):
        self.name = name
        self.seen = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={
                "object": "list",
                "data": [{"id": self.name, "object": "model", "meta": {"n_ctx": 1048576}}],
                "models": [{"id": self.name, "object": "model"}]})
        body = json.loads(request.content)
        self.seen.append((request.url.path, body))
        if body.get("model") != self.name:
            return httpx.Response(404, json={"error": "model_not_found"})
        return httpx.Response(200, json={"model": body["model"], "ok": True})


def make(engine):
    cfg = {"engine_base": "http://engine", "agentic_base": "http://agentic",
           "model_aliases": ["current", "model-b"]}
    gw = gateway.Gateway.__new__(gateway.Gateway)
    gw.cfg = cfg
    gw.client = httpx.AsyncClient(transport=httpx.MockTransport(engine))
    gw.aliases = tuple(cfg["model_aliases"])
    gw._served = (0.0, None)
    gw._served_lock = asyncio.Lock()
    return gw


class AliasTest(unittest.TestCase):
    def test_models_list(self):
        gw = make(FakeEngine())
        status, data, _ = asyncio.run(gw._engine_models())
        out = gw.with_aliases(data)
        self.assertEqual([d["id"] for d in out["data"]],
                         ["model-a", "current", "model-b"])
        self.assertEqual(out["data"][1]["meta"], {"n_ctx": 1048576})
        self.assertEqual([m["id"] for m in out["models"]],
                         ["model-a", "current", "model-b"])

    def test_alias_equal_to_real_not_duplicated(self):
        gw = make(FakeEngine("model-b"))
        _, data, _ = asyncio.run(gw._engine_models())
        self.assertEqual([d["id"] for d in gw.with_aliases(data)["data"]],
                         ["model-b", "current"])

    def test_served_follows_switch(self):
        eng = FakeEngine()
        gw = make(eng)
        self.assertEqual(asyncio.run(gw.served_model()), "model-a")
        eng.name = "model-b"
        self.assertEqual(asyncio.run(gw.served_model()), "model-a")  # cached
        gw.forget_served()
        self.assertEqual(asyncio.run(gw.served_model()), "model-b")

    def test_engine_down_keeps_last(self):
        eng = FakeEngine()
        gw = make(eng)
        asyncio.run(gw.served_model())

        def down(request):
            raise httpx.ConnectError("down")
        gw.client = httpx.AsyncClient(transport=httpx.MockTransport(down))
        self.assertEqual(asyncio.run(gw.served_model(refresh=True)), "model-a")


if __name__ == "__main__":
    unittest.main()
