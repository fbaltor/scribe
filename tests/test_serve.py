"""Tests for scribe.serve -- stdlib unittest, faster-whisper mocked at the seam.

Spins the real ThreadingHTTPServer on an ephemeral loopback port with a fake
model, then drives it with http.client, so the multipart parsing, routing and
response shapes are exercised end to end without any engine.
"""
from __future__ import annotations

import http.client
import json
import os
import threading
import unittest
from http.server import ThreadingHTTPServer
from unittest import mock

from scribe import serve


class _Seg:
    def __init__(self, text: str) -> None:
        self.text = text


class FakeModel:
    """Records transcribe() calls; returns canned segments."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def transcribe(self, path, **kw):
        with open(path, "rb") as f:
            kw["audio"] = f.read()
        self.calls.append(kw)
        return iter([_Seg(" hello "), _Seg("world ")]), mock.Mock(language="en")


def _multipart(fields: dict[str, bytes], boundary: str = "XbOuNdArYx") -> tuple[str, bytes]:
    parts = []
    for name, value in fields.items():
        disp = f'form-data; name="{name}"'
        if name == "file":
            disp += '; filename="audio.wav"'
        parts.append(
            f"--{boundary}\r\nContent-Disposition: {disp}\r\n\r\n".encode() + value + b"\r\n"
        )
    body = b"".join(parts) + f"--{boundary}--\r\n".encode()
    return f"multipart/form-data; boundary={boundary}", body


class ParseMultipartTests(unittest.TestCase):
    def test_extracts_file_and_text_fields(self):
        ctype, body = _multipart({"file": b"RIFF\x00\x01bytes", "language": b"pt"})
        fields = serve.parse_multipart(ctype, body)
        self.assertEqual(fields["file"], b"RIFF\x00\x01bytes")
        self.assertEqual(fields["language"], b"pt")

    def test_rejects_non_multipart(self):
        with self.assertRaises(ValueError):
            serve.parse_multipart("application/json", b"{}")

    def test_binary_payload_survives_high_bytes(self):
        blob = bytes(range(256)) * 4
        ctype, body = _multipart({"file": blob})
        self.assertEqual(serve.parse_multipart(ctype, body)["file"], blob)


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = FakeModel()
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(cls.model, "fake"))
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.model.calls.clear()

    def _post(self, path: str, fields: dict[str, bytes]):
        ctype, body = _multipart(fields)
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.request("POST", path, body=body,
                     headers={"Content-Type": ctype, "Content-Length": str(len(body))})
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        return resp.status, resp.getheader("Content-Type", ""), data

    def test_health_reports_model(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.request("GET", "/health")
        resp = conn.getresponse()
        self.assertEqual(resp.status, 200)
        self.assertEqual(json.loads(resp.read()), {"status": "ok", "model": "fake"})

    def test_transcription_returns_openai_json_shape(self):
        status, ctype, data = self._post(serve.TRANSCRIPTIONS_PATH,
                                         {"file": b"RIFFfake", "model": b"whisper-1"})
        self.assertEqual(status, 200)
        self.assertTrue(ctype.startswith("application/json"))
        self.assertEqual(json.loads(data), {"text": "hello world"})
        self.assertEqual(self.model.calls[0]["audio"], b"RIFFfake")
        self.assertIsNone(self.model.calls[0]["language"])  # no field -> auto-detect

    def test_language_field_is_forwarded_and_auto_means_none(self):
        self._post(serve.TRANSCRIPTIONS_PATH, {"file": b"x", "language": b"pt"})
        self._post(serve.TRANSCRIPTIONS_PATH, {"file": b"x", "language": b"auto"})
        self.assertEqual(self.model.calls[0]["language"], "pt")
        self.assertIsNone(self.model.calls[1]["language"])

    def test_response_format_text(self):
        status, ctype, data = self._post(serve.TRANSCRIPTIONS_PATH,
                                         {"file": b"x", "response_format": b"text"})
        self.assertEqual(status, 200)
        self.assertTrue(ctype.startswith("text/plain"))
        self.assertEqual(data, b"hello world")

    def test_missing_file_part_is_400(self):
        status, _, data = self._post(serve.TRANSCRIPTIONS_PATH, {"language": b"en"})
        self.assertEqual(status, 400)
        self.assertIn("file", json.loads(data)["error"])
        self.assertEqual(self.model.calls, [])

    def test_unknown_path_is_404(self):
        status, _, _ = self._post("/v1/other", {"file": b"x"})
        self.assertEqual(status, 404)

    def test_engine_failure_is_500(self):
        with mock.patch.object(self.model, "transcribe", side_effect=RuntimeError("boom")):
            status, _, data = self._post(serve.TRANSCRIPTIONS_PATH, {"file": b"x"})
        self.assertEqual(status, 500)
        self.assertIn("boom", json.loads(data)["error"])

    def test_temp_file_is_removed_after_request(self):
        seen: list[str] = []
        real = serve.tempfile.NamedTemporaryFile

        def spy(*a, **kw):
            tmp = real(*a, **kw)
            seen.append(tmp.name)
            return tmp

        with mock.patch.object(serve.tempfile, "NamedTemporaryFile", side_effect=spy):
            self._post(serve.TRANSCRIPTIONS_PATH, {"file": b"x"})
        self.assertEqual(len(seen), 1)
        self.assertFalse(os.path.exists(seen[0]))


class ResolversTests(unittest.TestCase):
    def test_model_precedence_flag_env_default(self):
        with mock.patch.dict(os.environ, {"SCRIBE_SERVE_MODEL": "small"}):
            self.assertEqual(serve._resolve_model("tiny"), "tiny")
            self.assertEqual(serve._resolve_model(None), "small")
        with mock.patch.dict(os.environ, {"SCRIBE_SERVE_MODEL": ""}):
            self.assertEqual(serve._resolve_model(None), serve.DEFAULT_MODEL)

    def test_port_precedence_flag_env_default(self):
        with mock.patch.dict(os.environ, {"SCRIBE_SERVE_PORT": "1234"}):
            self.assertEqual(serve._resolve_port(9), 9)
            self.assertEqual(serve._resolve_port(None), 1234)
        with mock.patch.dict(os.environ, {"SCRIBE_SERVE_PORT": ""}):
            self.assertEqual(serve._resolve_port(None), serve.DEFAULT_PORT)

    def test_serve_wraps_model_load_failure(self):
        from scribe.transcribe import TranscribeError
        with (
            mock.patch.object(serve, "_load_model", side_effect=TranscribeError("no model")),
            self.assertRaises(serve.ServeError),
        ):
            serve.serve(port=0)

    def test_serve_wraps_bind_failure(self):
        taken = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(FakeModel(), "f"))
        try:
            with (
                mock.patch.object(serve, "_load_model", return_value=FakeModel()),
                self.assertRaises(serve.ServeError),
            ):
                serve.serve(port=taken.server_address[1])
        finally:
            taken.server_close()


if __name__ == "__main__":
    unittest.main()
