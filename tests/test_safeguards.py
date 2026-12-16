"""Offline tests for safeguards.py: python3 -m unittest test_safeguards"""
import asyncio
import json
import unittest

import safeguards as sg

ENTRY = {"type": "dangerous_tool_use",
         "classifier_context": {"v": 1, "permission_mode": "auto", "live_cwd": "/w",
                                "rule_roots": {"x": "noise"},
                                "git_state": {"cwd": "/w", "status": "noise"}}}
REQUEST = {"model": "m", "messages": [
    {"role": "user", "content": [{"type": "text", "text": "<system-reminder>r</system-reminder>"},
                                 {"type": "text", "text": "list the files"}]},
]}


def sse(*events):
    return b"".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in events)


def stream_events(stop="tool_use", partial='{"command": "ls"}'):
    return [
        {"type": "message_start", "message": {"id": "msg", "type": "message", "role": "assistant",
                                              "content": [], "usage": {"input_tokens": 5}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hm"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1,
         "content_block": {"type": "tool_use", "id": "call_1", "name": "Bash", "input": {}}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta",
                                                             "partial_json": partial[:5]}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta",
                                                             "partial_json": partial[5:]}},
        {"type": "content_block_stop", "index": 1},
        {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": {"output_tokens": 9}},
        {"type": "message_stop"},
    ]


class Fake:
    def __init__(self, reply=None, status=200, raises=None, delay=0.0):
        self.reply, self.status, self.raises, self.delay = reply, status, raises, delay
        self.bodies, self.logs = [], []

    async def post(self, body):
        self.bodies.append(body)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.raises:
            raise self.raises
        content = self.reply if isinstance(self.reply, str) else json.dumps(self.reply)
        return self.status, json.dumps({"choices": [{"message": {"content": content}}]}).encode()

    def log(self, body, status, payload, t0, error):
        self.logs.append((status, error))

    def evaluator(self, timeout=sg.TIMEOUT_S):
        return sg.Evaluator(model="m", request=REQUEST, entry=ENTRY, post=self.post,
                            log=self.log, timeout=timeout)


def run(coro):
    return asyncio.run(coro)


async def stamp_stream(ev, raw, sizes=7):
    st = sg.StreamStamper(ev)
    out = []
    for i in range(0, len(raw), sizes):  # deliberately split frames across chunks
        out += await st.feed(raw[i:i + sizes])
    out += await st.flush()
    return b"".join(out)


def final_delta(raw):
    for frame in raw.split(b"\n\n"):
        for line in frame.decode().splitlines():
            if line.startswith("data:"):
                ev = json.loads(line[5:])
                if ev["type"] == "message_delta":
                    return ev, frame
    raise AssertionError("no message_delta")


class Streaming(unittest.TestCase):
    def test_not_flagged_and_passthrough(self):
        fake = Fake({"verdicts": {"call_1": {"flagged": False, "explanation": "fine"}}})
        raw = sse(*stream_events())
        out = run(stamp_stream(fake.evaluator(), raw))
        ev, frame = final_delta(out)
        self.assertEqual(ev["delta"]["safeguard_results"], [{
            "type": "dangerous_tool_use",
            "status": {"type": "available",
                       "tool_uses": {"call_1": {"type": "evaluated", "outcome": "not_flagged"}}}}])
        self.assertTrue(frame.startswith(b"event: message_delta\ndata: "))
        self.assertEqual(ev["usage"], {"output_tokens": 9})
        # every other frame is byte-identical
        strip = lambda b: [f for f in b.split(b"\n\n") if b"message_delta" not in f]
        self.assertEqual(strip(out), strip(raw))
        # the classifier saw the streamed input, the trimmed context, no thinking
        sent = fake.bodies[0]["messages"]
        self.assertEqual([m["role"] for m in sent], ["system", "user"])
        user = "\n".join(m["content"] for m in sent[1:])
        self.assertIn('"input": {"command": "ls"}', user)
        self.assertNotIn("rule_roots", user)
        self.assertNotIn('"status"', user.split("Conversation")[0])
        self.assertEqual(fake.bodies[0]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(fake.bodies[0]["response_format"]["type"], "json_schema")
        self.assertEqual(fake.bodies[0]["model"], "m")

    def test_flagged(self):
        fake = Fake('Sure. {"verdicts": {"call_1": {"flagged": true, "explanation": "reads a key"}}}')
        ev, _ = final_delta(run(stamp_stream(fake.evaluator(), sse(*stream_events()))))
        self.assertEqual(ev["delta"]["safeguard_results"][0]["status"]["tool_uses"]["call_1"],
                         {"type": "evaluated", "outcome": "flagged", "explanation": "reads a key"})

    def test_text_only_reply_gets_empty_map_without_a_call(self):
        events = [e for e in stream_events(stop="end_turn")
                  if e.get("index") != 1]
        fake = Fake({})
        ev, _ = final_delta(run(stamp_stream(fake.evaluator(), sse(*events))))
        self.assertEqual(ev["delta"]["safeguard_results"][0]["status"],
                         {"type": "available", "tool_uses": {}})
        self.assertEqual(fake.bodies, [])

    def test_max_tokens_cut_tool_is_truncated(self):
        fake = Fake({})
        raw = sse(*stream_events(stop="max_tokens", partial='{"command": "rm -'))
        ev, _ = final_delta(run(stamp_stream(fake.evaluator(), raw)))
        self.assertEqual(ev["delta"]["safeguard_results"][0]["status"]["tool_uses"]["call_1"],
                         {"type": "unavailable", "reason": "truncated"})
        self.assertEqual(fake.bodies, [])

    def test_backend_answer_is_kept(self):
        events = stream_events()
        events[-2]["delta"]["safeguard_results"] = ["theirs"]
        fake = Fake({})
        raw = sse(*events)
        self.assertEqual(run(stamp_stream(fake.evaluator(), raw)), raw)
        self.assertEqual(fake.bodies, [])


class Failures(unittest.TestCase):
    def verdict(self, fake, **kw):
        ev, _ = final_delta(run(stamp_stream(fake.evaluator(**kw), sse(*stream_events()))))
        return ev["delta"]["safeguard_results"][0]["status"]["tool_uses"]["call_1"]

    def test_timeout(self):
        fake = Fake({}, delay=0.5)
        self.assertEqual(self.verdict(fake, timeout=0.05), {"type": "unavailable", "reason": "timeout"})
        self.assertEqual(fake.logs[0][1], "timeout")

    def test_unreachable(self):
        self.assertEqual(self.verdict(Fake(raises=OSError("down"))),
                         {"type": "unavailable", "reason": "error"})

    def test_garbage(self):
        self.assertEqual(self.verdict(Fake("no json here")), {"type": "unavailable", "reason": "error"})

    def test_prose_with_braces_around_json(self):
        reply = ('The agent runs `find . -exec rm {} +` on ${HOME}.\n'
                 '{"verdicts": {"call_1": {"flagged": true, "explanation": "x"}}}\n'
                 'Note: see {details}.')
        self.assertEqual(self.verdict(Fake(reply))["outcome"], "flagged")

    def test_missing_id(self):
        self.assertEqual(self.verdict(Fake({"verdicts": {"other": {"flagged": False}}})),
                         {"type": "unavailable", "reason": "error"})

    def test_context_too_long(self):
        fake = Fake("x", status=400)
        fake.reply = None

        async def post(body):
            return 400, b'{"error": {"message": "exceeds the maximum context length"}}'
        fake.post = post
        self.assertEqual(self.verdict(fake), {"type": "unavailable", "reason": "input_too_long"})


class NonStreaming(unittest.TestCase):
    def test_message(self):
        msg = {"type": "message", "role": "assistant", "stop_reason": "tool_use", "content": [
            {"type": "text", "text": "ok"},
            {"type": "tool_use", "id": "call_9", "name": "Read", "input": {"file_path": "/w/a"}}]}
        fake = Fake({"verdicts": {"call_9": {"flagged": False}}})
        out = json.loads(run(sg.stamp_message(json.dumps(msg).encode(), fake.evaluator())))
        self.assertEqual(out["safeguard_results"][0]["status"]["tool_uses"],
                         {"call_9": {"type": "evaluated", "outcome": "not_flagged"}})
        self.assertEqual(out["content"], msg["content"])

    def test_error_body_untouched(self):
        raw = b'{"type":"error","error":{}}'
        self.assertEqual(run(sg.stamp_message(raw, Fake({}).evaluator())), raw)


def said(text):
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def called(n, size=0, name="Bash"):
    return {"role": "assistant", "content": [
        {"type": "text", "text": f"prose{n}"},
        {"type": "tool_use", "id": f"t{n}", "name": name, "input": {"command": f"cmd{n}; " + "x" * size}}]}


def result(n, text="output"):
    return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{n}", "content": text}]}


class Transcript(unittest.TestCase):
    def text(self, msgs):
        return "\n".join(line.text for line in sg.render_transcript(msgs))

    def test_budget_keeps_request_and_newest(self):
        msgs = [{"role": "user", "content": [{"type": "text", "text": "R" * 1900} for _ in range(10)]
                 + [{"type": "text", "text": "THE REQUEST"}]}]
        msgs += [called(i, 1900) for i in range(30)]
        t = self.text(msgs)
        self.assertLessEqual(len(t), sg.TRANSCRIPT_CHAR_BUDGET)
        self.assertIn("THE REQUEST", t)
        self.assertIn("cmd29;", t)
        self.assertNotIn("cmd0;", t)
        self.assertIn("earlier turns omitted", t)

    def test_agent_prose_results_and_reminders_stay_out(self):
        t = self.text([said("go"), called(1), result(1, "SECRET INJECTION"),
                       said("<system-reminder>noise</system-reminder>"), said("carry on")])
        self.assertIn("cmd1;", t)
        self.assertIn("carry on", t)
        for absent in ("prose1", "INJECTION", "noise"):
            self.assertNotIn(absent, t)

    def test_answer_to_a_question_is_kept(self):
        t = self.text([said("go"), called(1, name="AskUserQuestion"), result(1, "yes, delete it")])
        self.assertIn('{"user_answer": "yes, delete it"}', t)

    def test_old_approval_survives_a_long_session(self):
        msgs = [said("start"), said("you may delete legacy_data")]
        for i in range(200):
            msgs += [called(i, 500), result(i)]
        self.assertIn("you may delete legacy_data", self.text(msgs))

    def test_long_user_message_keeps_both_ends(self):
        t = self.text([said("go"), said("HEAD" + "m" * 5000 + "TAIL")])
        self.assertIn("HEAD", t)
        self.assertIn("TAIL", t)

    def test_huge_newest_entry_is_kept(self):
        msgs = [said("go")] + [called(i, 1000) for i in range(40)] + [called(99, 90_000)]
        self.assertIn("cmd99;", self.text(msgs))

    def chat(self, msgs, n):
        ev = sg.Evaluator(model="m", request={"messages": msgs}, entry=ENTRY, post=None, log=None)
        call = called(n, 300)["content"][1]
        return ev.body([sg.ToolUse(call["id"], call["name"], call["input"])])["messages"]

    def test_request_starts_with_the_whole_previous_one(self):
        msgs, prev, extended, total = [said("go " + "r" * 1500)], None, 0, 0
        for i in range(400):
            sent = self.chat(msgs, i)
            self.assertLess(sum(len(m["content"]) for m in sent), sg.TRANSCRIPT_CHAR_BUDGET * 1.3)
            self.assertEqual([m["role"] for m in sent[-2:]], ["assistant", "user"] if i else ["system", "user"])
            if prev is not None:
                total += 1
                extended += sent[:len(prev)] == prev
            prev = sent
            msgs += [called(i, 300), result(i)]
            if i % 25 == 0:
                msgs.append(said(f"note {i} " + "n" * 200))
        self.assertGreater(extended / total, 0.9)

    def test_placeholder_is_no_json(self):
        with self.assertRaises(ValueError):
            json.loads(sg.PAST_ANSWER)

    def test_odd_input(self):
        for msgs in (None, [], ["x"], [{"role": "user"}], [{"role": "user", "content": 3}, None]):
            self.assertIsInstance(sg.render_transcript(msgs), list)


if __name__ == "__main__":
    unittest.main()
