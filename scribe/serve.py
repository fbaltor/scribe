"""Local speech-to-text HTTP server (OpenAI-compatible) for dictation clients.

Keeps one faster-whisper model resident and answers
``POST /v1/audio/transcriptions`` (multipart/form-data: ``file``, optional
``model``/``language``/``prompt``/``response_format``) with ``{"text": ...}``,
the shape the OpenAI Whisper API returns. Anything that speaks that API can use
it -- the concrete consumer is voxtype's ``[whisper] mode = "remote"`` push-to-
talk dictation, whose bundled whisper.cpp build is ~15x slower than CTranslate2
on this CPU (measured 2026-09-12 on a 7.5 s clip: 28 s vs 1.8 s).

Loopback only by default (``127.0.0.1``): the server has no auth and accepts
raw audio. ``GET /health`` reports the loaded model. The ``model`` form field is
ignored (one resident model, chosen at startup); ``language`` is honored, with
``auto``/empty meaning detect (detection costs ~1 s extra on ``small``).

Why stdlib ``http.server`` and not a framework: scribe's minimal-deps ladder
(capture stdlib-only, transcribe adds faster-whisper, everything else adds
nothing) -- this stage adds nothing either.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from email.message import Message
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .transcribe import BEAM_SIZE, VAD_FILTER, TranscribeError, _load_model

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 9977
# `base` over transcribe's `small`: dictation wants latency (1.8 s vs 5 s on a
# 7.5 s clip with language detection); meeting transcripts want accuracy.
DEFAULT_MODEL = "base"
TRANSCRIPTIONS_PATH = "/v1/audio/transcriptions"
MAX_BODY_BYTES = 64 * 1024 * 1024  # 16 kHz mono 16-bit WAV: ~35 min


class ServeError(RuntimeError):
    """The server cannot start (bad port, model failed to load)."""


def _resolve_model(cli: str | None) -> str:
    """Model precedence: CLI flag > ``SCRIBE_SERVE_MODEL`` env > default."""
    return cli or os.environ.get("SCRIBE_SERVE_MODEL") or DEFAULT_MODEL


def _resolve_port(cli: int | None) -> int:
    """Port precedence: CLI flag > ``SCRIBE_SERVE_PORT`` env > default."""
    if cli is not None:
        return cli
    env = os.environ.get("SCRIBE_SERVE_PORT")
    return int(env) if env else DEFAULT_PORT


def parse_multipart(content_type: str, body: bytes) -> dict[str, bytes]:
    """Return ``{field-name: raw-bytes}`` for a multipart/form-data body.

    Uses the stdlib email parser (``cgi.FieldStorage`` is gone in 3.13). File
    parts keep their bytes; text parts are returned as bytes too -- callers
    decode. Raises ``ValueError`` when the body is not multipart.
    """
    if not content_type.lower().startswith("multipart/form-data"):
        raise ValueError(f"expected multipart/form-data, got {content_type!r}")
    head = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode()
    msg: Message = BytesParser(policy=HTTP).parsebytes(head + body)
    if not msg.is_multipart():
        raise ValueError("multipart body has no parts")
    fields: dict[str, bytes] = {}
    for part in msg.iter_parts():  # type: ignore[attr-defined]  # policy=HTTP -> EmailMessage
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True)
        fields[str(name)] = payload if isinstance(payload, bytes) else b""
    return fields


def _transcribe_bytes(model, audio: bytes, language: str | None, lock: threading.Lock) -> str:
    """Run the resident model on one in-memory clip; return the joined text.

    faster-whisper decodes from a path (PyAV), so the clip goes through a temp
    file. The lock serializes inference: one CPU, one clip at a time.
    """
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(audio)
        path = Path(tmp.name)
    try:
        with lock:
            segments, _info = model.transcribe(
                str(path), beam_size=BEAM_SIZE, vad_filter=VAD_FILTER, language=language
            )
            return " ".join(s.text.strip() for s in segments).strip()
    finally:
        path.unlink(missing_ok=True)


def make_handler(model, model_name: str) -> type[BaseHTTPRequestHandler]:
    """Build the request handler class closed over the resident model."""
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        server_version = "scribe-serve/0.1"

        def log_message(self, fmt: str, *args) -> None:  # progress to stderr, one line
            sys.stderr.write(f"serve: {fmt % args}\n")

        def _json(self, status: int, payload: dict) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802 - http.server API
            if self.path == "/health":
                self._json(200, {"status": "ok", "model": model_name})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802 - http.server API
            if self.path != TRANSCRIPTIONS_PATH:
                self._json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > MAX_BODY_BYTES:
                self._json(400, {"error": f"bad Content-Length {length}"})
                return
            body = self.rfile.read(length)
            try:
                fields = parse_multipart(self.headers.get("Content-Type", ""), body)
            except ValueError as e:
                self._json(400, {"error": str(e)})
                return
            audio = fields.get("file")
            if not audio:
                self._json(400, {"error": "missing 'file' part"})
                return
            language = fields.get("language", b"").decode(errors="replace").strip() or None
            if language and language.lower() == "auto":
                language = None
            try:
                text = _transcribe_bytes(model, audio, language, lock)
            except Exception as e:  # noqa: BLE001 - any engine failure is a 500 to the client
                self._json(500, {"error": f"transcription failed: {e}"})
                return
            fmt = fields.get("response_format", b"json").decode(errors="replace").strip()
            if fmt == "text":
                data = text.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self._json(200, {"text": text})

    return Handler


def serve(
    host: str = DEFAULT_HOST, port: int | None = None, model: str | None = None
) -> None:
    """Load the model, then block serving HTTP until interrupted.

    Raises ``ServeError`` if the model cannot load or the port cannot bind.
    """
    name = _resolve_model(model)
    bound_port = _resolve_port(port)
    print(f"serve: loading model {name!r} ...", file=sys.stderr)
    try:
        resident = _load_model(name)
    except TranscribeError as e:
        raise ServeError(str(e)) from e
    try:
        httpd = ThreadingHTTPServer((host, bound_port), make_handler(resident, name))
    except OSError as e:
        raise ServeError(f"Could not bind {host}:{bound_port}: {e}") from e
    print(
        f"serve: ready on http://{host}:{bound_port}{TRANSCRIPTIONS_PATH} (model {name!r})",
        file=sys.stderr,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
