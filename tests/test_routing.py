"""Path allow-list, form field reading and blob media types."""
import unittest

import admin
import gateway


class CleanPath(unittest.TestCase):
    def test_plain_paths_are_unchanged(self):
        for p in ("/v1/models", "/v1/chat/completions", "/v1/models/", "/"):
            self.assertEqual(gateway.clean_path(p), p)

    def test_dot_segments_are_resolved(self):
        self.assertEqual(gateway.clean_path("/v1/models/../../flush_cache"), "/flush_cache")
        self.assertEqual(gateway.clean_path("/v1/./models"), "/v1/models")
        self.assertEqual(gateway.clean_path("/v1//models"), "/v1/models")

    def test_climbing_above_root_is_refused(self):
        self.assertIsNone(gateway.clean_path("/../etc/passwd"))
        self.assertIsNone(gateway.clean_path("/v1/../../x"))

    def test_odd_characters_are_refused(self):
        self.assertIsNone(gateway.clean_path("/v1\\models"))
        self.assertIsNone(gateway.clean_path("/v1/models\x00"))
        self.assertIsNone(gateway.clean_path("v1/models"))


class RouteFor(unittest.TestCase):
    def gw(self, **cfg):
        base = {"engine_base": "http://engine", "agentic_base": None,
                "stt_base": None, "tts_base": None}
        base.update(cfg)
        return gateway.Gateway(None, None, base)

    def route(self, gw, raw):
        p = gateway.clean_path(raw)
        return gw.route_for(p) if p is not None else None

    def test_traversal_cannot_reach_unlisted_engine_paths(self):
        gw = self.gw()
        self.assertIsNone(self.route(gw, "/v1/models/../../flush_cache"))
        self.assertIsNone(self.route(gw, "/v1/chat/completions/../../collective_rpc"))

    def test_traversal_landing_on_a_listed_path_is_routed_by_where_it_lands(self):
        gw = self.gw()
        self.assertEqual(self.route(gw, "/v1/models/../chat/completions"), "http://engine")

    def test_prefixes_match_whole_segments(self):
        gw = self.gw()
        self.assertEqual(gw.route_for("/health"), "http://engine")
        self.assertIsNone(gw.route_for("/healthz"))
        self.assertIsNone(gw.route_for("/metrics_dump"))
        self.assertEqual(gw.route_for("/v1/models/some-model"), "http://engine")

    def test_voice_list_is_read_only_and_needs_a_tts_upstream(self):
        self.assertIsNone(self.gw().route_for("/v1/audio/voices"))
        gw = self.gw(tts_base="http://tts")
        self.assertEqual(gw.route_for("/v1/audio/voices", "GET"), "http://tts")
        self.assertIsNone(gw.route_for("/v1/audio/voices", "POST"))
        self.assertIsNone(gw.route_for("/v1/audio/voices/x"))

    def test_messages_go_to_the_engine_without_an_agentic_upstream(self):
        self.assertEqual(self.gw().route_for("/v1/messages"), "http://engine")
        gw = self.gw(agentic_base="http://agentic")
        self.assertEqual(gw.route_for("/v1/messages"), "http://agentic")
        self.assertEqual(gw.route_for("/v1/messages/count_tokens"), "http://agentic")
        self.assertIsNone(gw.route_for("/v1/messagesX"))

    def test_speech_paths_need_their_upstream(self):
        self.assertIsNone(self.gw().route_for("/v1/audio/transcriptions"))
        self.assertIsNone(self.gw().route_for("/v1/audio/speech"))
        gw = self.gw(stt_base="http://stt", tts_base="http://tts")
        self.assertEqual(gw.route_for("/v1/audio/transcriptions"), "http://stt")
        self.assertEqual(gw.route_for("/v1/audio/speech"), "http://tts")


class MultipartField(unittest.TestCase):
    CT = "multipart/form-data; boundary=XX"

    def form(self, *parts):
        body = b""
        for name, value, filename in parts:
            disp = f'form-data; name="{name}"'
            if filename:
                disp += f'; filename="{filename}"'
            body += (b"--XX\r\nContent-Disposition: " + disp.encode()
                     + b"\r\n\r\n" + value + b"\r\n")
        return body + b"--XX--\r\n"

    def test_reads_a_text_field_and_skips_files(self):
        raw = self.form(("file", b"model=fake", "a.wav"), ("model", b"whisper", None))
        self.assertEqual(gateway.multipart_field(raw, self.CT, "model"), "whisper")

    def test_a_repeated_field_is_not_believed(self):
        raw = self.form(("model", b"a", None), ("model", b"b", None))
        self.assertIsNone(gateway.multipart_field(raw, self.CT, "model"))

    def test_not_a_form(self):
        self.assertIsNone(gateway.multipart_field(b"{}", "application/json", "model"))


class BlobMediaTypes(unittest.TestCase):
    def test_images_and_audio_keep_their_type(self):
        for m in ("image/png", "image/jpeg", "audio/wav", "audio/mpeg; codecs=x"):
            self.assertTrue(admin._renderable(m), m)

    def test_anything_a_browser_could_run_is_opaque(self):
        for m in ("text/html", "image/svg+xml", "application/json",
                  "application/xhtml+xml", "video/mp4", "", None):
            self.assertFalse(admin._renderable(m), m)


if __name__ == "__main__":
    unittest.main()
