"""Behavior tests for `scribe transcribe` single-audio-file mode (+ CLI surface).

Contract: ``scribe transcribe <audio-file>`` (e.g. a WhatsApp voice note .ogg)
transcribes that one file into a sibling dir named after the file's stem,
producing the same artifact shapes as meeting mode (``<stem>.json``,
``transcript.txt``, ``transcript.json``) with every segment labeled "Speaker",
so ``scribe summarize <output-dir>`` works unchanged.

Same seam-mocking rules as test_transcribe.py: faster-whisper is never imported
for real (``_load_model`` is patched with a fake model), audio files are merely
``touch()``ed -- no network, no weights, no decoding. Written test-first:
single-file-mode tests are RED against the meeting-only implementation; tests
documented as regression guards are green.
"""
import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from scribe import __main__ as cli
from scribe import transcribe as tr


def _seg(start, end, text):
    """A stand-in for a faster-whisper Segment (attribute access)."""
    return types.SimpleNamespace(start=start, end=end, text=text)


class _FakeModel:
    """Stand-in for a loaded WhisperModel; maps audio basename -> (segments, lang)."""

    def __init__(self, per_file):
        self.per_file = per_file
        self.calls = []  # (basename, language) per transcribe() call

    def transcribe(self, audio, beam_size=None, vad_filter=None, language=None):
        name = Path(audio).name
        self.calls.append((name, language))
        segments, lang = self.per_file[name]
        return iter(segments), types.SimpleNamespace(language=lang)


class _FailingModel:
    """Stand-in for a loaded model whose decode blows up (corrupt / non-audio input).

    Mirrors _FakeModel's call signature so the seam is exercised identically; the
    engine itself (faster-whisper / PyAV) is never imported.
    """

    def __init__(self, exc):
        self.exc = exc
        self.calls = []  # basenames the engine was asked to decode

    def transcribe(self, audio, beam_size=None, vad_filter=None, language=None):
        self.calls.append(Path(audio).name)
        raise self.exc


# Realistic engine failures for the two sources named in the contract: a file that
# is not audio at all, and a truncated/corrupt voice note. Messages are verbatim-
# flavored PyAV/faster-whisper text; the exception *types* differ on purpose.
DECODE_FAILURES = [
    ("non-audio file", RuntimeError("Invalid data found when processing input")),
    ("truncated voice note", ValueError("Failed to load audio: EOF while reading data")),
]


@contextlib.contextmanager
def _decoding_fails(exc):
    """Patch the engine seam with a model whose ``transcribe()`` raises ``exc``."""
    model = _FailingModel(exc)
    with mock.patch.object(tr, "_load_model", return_value=model), \
         mock.patch.dict("os.environ", {}, clear=True), \
         contextlib.redirect_stderr(io.StringIO()):
        yield model


def _run_single(tmp, name="voice_note.ogg", segs=None, lang="en", env=None, **kwargs):
    """Touch a fake audio file in ``tmp`` and transcribe it with the engine mocked.

    Returns ``(returned_path, expected_output_dir, fake_model)``. The env is
    cleared (bar ``env``) so ambient SCRIBE_* vars never leak into a test.
    """
    audio = Path(tmp) / name
    audio.touch()
    if segs is None:
        segs = [_seg(0.0, 2.0, "ola")]
    fake = _FakeModel({name: (segs, lang)})
    with mock.patch.object(tr, "_load_model", return_value=fake), \
         mock.patch.dict("os.environ", env or {}, clear=True), \
         contextlib.redirect_stderr(io.StringIO()):
        out = tr.transcribe(audio, **kwargs)
    return out, audio.parent / audio.stem, fake


def _run_single_with_loader(tmp, env, **kwargs):
    """Like _run_single but exposes the ``_load_model`` mock for resolution asserts."""
    audio = Path(tmp) / "note.ogg"
    audio.touch()
    fake = _FakeModel({"note.ogg": ([_seg(0.0, 1.0, "x")], "en")})
    loader = mock.MagicMock(return_value=fake)
    with mock.patch.object(tr, "_load_model", loader), \
         mock.patch.dict("os.environ", env, clear=True), \
         contextlib.redirect_stderr(io.StringIO()):
        tr.transcribe(audio, **kwargs)
    return loader, fake


def _loaded_model_name(loader):
    """The model name ``_load_model`` was invoked with (positional or keyword)."""
    args = loader.call_args
    vals = list(args.args) + list(args.kwargs.values())
    return vals[0]


class SingleFileOutputsTests(unittest.TestCase):
    def test_writes_exact_artifact_set_into_sibling_stem_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, outdir, _ = _run_single(tmp, name="voice_note.ogg")
            self.assertEqual(outdir, Path(tmp) / "voice_note")
            self.assertTrue(outdir.is_dir())
            # literal filenames on purpose: the artifact names are a cross-stage
            # pipeline contract with summarize -- a constant rename must fail here
            self.assertEqual(
                sorted(p.name for p in outdir.iterdir()),
                sorted(["voice_note.json", "transcript.txt", "transcript.json"]),
            )

    def test_stem_json_carries_detected_language_and_stripped_segments(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, outdir, _ = _run_single(
                tmp, segs=[_seg(0.0, 2.0, "  ola pessoal  ")], lang="pt"
            )
            payload = json.loads(
                (outdir / "voice_note.json").read_text(encoding="utf-8")
            )
            # same schema as mic.json: detected language + start/end/stripped text
            self.assertEqual(payload, {
                "language": "pt",
                "segments": [{"start": 0.0, "end": 2.0, "text": "ola pessoal"}],
            })

    def test_transcript_lines_use_speaker_label_with_meeting_mode_formatting(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, _, _ = _run_single(tmp, segs=[_seg(3.0, 4.0, "  hi there ")])
            # [hh:mm:ss] label, stripped text, trailing newline when non-empty
            self.assertEqual(
                out.read_text(encoding="utf-8"), "[00:00:03] Speaker: hi there\n"
            )

    def test_transcript_json_segments_labeled_speaker_and_ordered_by_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, outdir, _ = _run_single(
                tmp, segs=[_seg(5.0, 6.0, "later"), _seg(1.0, 2.0, "earlier")]
            )
            data = json.loads(
                (outdir / tr.TRANSCRIPT_JSON).read_text(encoding="utf-8")
            )
            self.assertEqual(data, {"segments": [
                {"start": 1.0, "end": 2.0, "label": "Speaker", "text": "earlier"},
                {"start": 5.0, "end": 6.0, "label": "Speaker", "text": "later"},
            ]})

    def test_zero_segments_write_empty_transcript_txt(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, outdir, _ = _run_single(tmp, segs=[])
            self.assertEqual(out.read_text(encoding="utf-8"), "")
            data = json.loads(
                (outdir / tr.TRANSCRIPT_JSON).read_text(encoding="utf-8")
            )
            self.assertEqual(data, {"segments": []})

    def test_returns_transcript_txt_path_inside_output_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, outdir, _ = _run_single(tmp)
            self.assertEqual(out, outdir / tr.TRANSCRIPT_TXT)

    def test_rerun_overwrites_previous_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, outdir, _ = _run_single(tmp, segs=[_seg(0.0, 1.0, "first pass")])
            second, _, _ = _run_single(
                tmp, segs=[_seg(0.0, 1.0, "second pass")], lang="pt"
            )
            self.assertEqual(first, second)
            text = (outdir / tr.TRANSCRIPT_TXT).read_text(encoding="utf-8")
            self.assertIn("second pass", text)
            self.assertNotIn("first pass", text)
            payload = json.loads(
                (outdir / "voice_note.json").read_text(encoding="utf-8")
            )
            self.assertEqual(payload["language"], "pt")


class SingleFileResolutionTests(unittest.TestCase):
    def test_model_flag_beats_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            loader, _ = _run_single_with_loader(
                tmp, {"SCRIBE_WHISPER_MODEL": "medium"}, model="base"
            )
        self.assertEqual(_loaded_model_name(loader), "base")

    def test_model_env_used_when_no_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            loader, _ = _run_single_with_loader(tmp, {"SCRIBE_WHISPER_MODEL": "medium"})
        self.assertEqual(_loaded_model_name(loader), "medium")

    def test_model_default_used_when_no_flag_and_no_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            loader, _ = _run_single_with_loader(tmp, {})
        self.assertEqual(_loaded_model_name(loader), tr.DEFAULT_MODEL)

    def test_language_flag_is_passed_to_engine(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, fake = _run_single_with_loader(tmp, {}, language="pt")
        self.assertEqual(fake.calls, [("note.ogg", "pt")])

    def test_language_env_used_when_no_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, fake = _run_single_with_loader(tmp, {"SCRIBE_WHISPER_LANG": "en"})
        self.assertEqual(fake.calls, [("note.ogg", "en")])

    def test_empty_language_env_counts_as_unset(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, fake = _run_single_with_loader(tmp, {"SCRIBE_WHISPER_LANG": ""})
        self.assertEqual(fake.calls, [("note.ogg", None)])


class SingleFileErrorTests(unittest.TestCase):
    def test_nonexistent_path_error_names_path_and_both_accepted_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "nope.ogg"
            with self.assertRaises(tr.TranscribeError) as cm:
                tr.transcribe(missing)
        msg = str(cm.exception)
        self.assertIn(str(missing), msg)
        self.assertIn("meeting", msg.lower())  # a meeting dir was one accepted input...
        self.assertIn("audio", msg.lower())    # ...an audio file the other

    def test_extensionless_file_output_dir_collision_raises_transcribe_error(self):
        # `voicenote` (no extension): the derived sibling output dir has the same
        # path as the file itself, so it cannot be created. Must surface as a
        # TranscribeError, never an uncaught OSError traceback -- and must not
        # misreport an existing file as "not found".
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "voicenote"
            audio.touch()
            fake = _FakeModel({"voicenote": ([_seg(0.0, 1.0, "x")], "en")})
            with mock.patch.object(tr, "_load_model", return_value=fake), \
                 contextlib.redirect_stderr(io.StringIO()), \
                 self.assertRaises(tr.TranscribeError) as cm:
                tr.transcribe(audio)
        self.assertNotIn("not found", str(cm.exception).lower())


    def test_stem_named_transcript_is_rejected_before_model_load(self):
        # transcript.ogg's per-file json would be transcript.json, colliding with
        # the merged artifact -- must be rejected up front, naming the conflict,
        # with no model load and no outputs
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "transcript.ogg"
            audio.touch()
            loader = mock.MagicMock()
            with mock.patch.object(tr, "_load_model", loader), \
                 contextlib.redirect_stderr(io.StringIO()), \
                 self.assertRaises(tr.TranscribeError) as cm:
                tr.transcribe(audio)
            self.assertIn("transcript.json", str(cm.exception))
            loader.assert_not_called()
            self.assertFalse((Path(tmp) / "transcript").exists())


class DefaultDirRegressionTests(unittest.TestCase):
    def test_no_arg_with_no_recordings_raises_transcribe_error(self):
        # regression guard: no positional still means "latest recording dir",
        # with the existing error when there are none (green pre-implementation)
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.dict("os.environ", {"SCRIBE_RECORDINGS_DIR": tmp}, clear=True), \
             self.assertRaises(tr.TranscribeError) as cm:
            tr.transcribe(None)
        self.assertIn("No recordings", str(cm.exception))


class CliSingleFileTests(unittest.TestCase):
    def test_cli_prints_only_transcript_path_to_stdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "note.ogg"
            audio.touch()
            fake = _FakeModel({"note.ogg": ([_seg(0.0, 1.0, "hello")], "en")})
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(sys, "argv", ["scribe", "transcribe", str(audio)]), \
                 mock.patch.object(tr, "_load_model", return_value=fake), \
                 mock.patch.dict("os.environ", {}, clear=True), \
                 contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                cli.main()
            expected = Path(tmp) / "note" / tr.TRANSCRIPT_TXT
            self.assertEqual(out.getvalue(), f"{expected}\n")

    def test_cli_nonexistent_path_exits_with_message_not_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "ghost.ogg"
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(sys, "argv", ["scribe", "transcribe", str(missing)]), \
                 contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                 self.assertRaises(SystemExit) as cm:
                cli.main()
        code = cm.exception.code
        self.assertIsInstance(code, str)  # sys.exit(message), not a traceback/int
        self.assertIn(str(missing), str(code))
        self.assertIn("audio", str(code).lower())

    def test_cli_help_describes_meeting_dir_or_audio_file_positional(self):
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["scribe", "transcribe", "--help"]), \
             contextlib.redirect_stdout(out), \
             self.assertRaises(SystemExit) as cm:
            cli.main()
        self.assertEqual(cm.exception.code, 0)
        help_text = " ".join(out.getvalue().split()).lower()  # undo argparse wrapping
        self.assertIn("meeting dir", help_text)
        self.assertIn("audio file", help_text)


class DecodeFailureTests(unittest.TestCase):
    """An engine explosion mid-decode must surface as a named TranscribeError."""

    def test_decode_failure_raises_transcribe_error_naming_the_offending_file(self):
        for case, exc in DECODE_FAILURES:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                audio = Path(tmp) / "voice_note.ogg"
                audio.touch()
                with _decoding_fails(exc), self.assertRaises(tr.TranscribeError) as cm:
                    tr.transcribe(audio)
                # the message must identify WHICH file failed, and keep the engine's
                # own reason so the failure is diagnosable
                self.assertIn("voice_note.ogg", str(cm.exception))
                self.assertIn(str(exc), str(cm.exception))

    def test_decode_failure_removes_the_derived_output_dir(self):
        for case, exc in DECODE_FAILURES:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                audio = Path(tmp) / "voice_note.ogg"
                audio.touch()
                with _decoding_fails(exc), self.assertRaises(tr.TranscribeError):
                    tr.transcribe(audio)
                self.assertFalse((Path(tmp) / "voice_note").exists())

    def test_decode_failure_leaves_a_preexisting_output_dir_and_its_contents_alone(self):
        # the run did not create the dir, so cleanup must not delete it
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "voice_note.ogg"
            audio.touch()
            outdir = Path(tmp) / "voice_note"
            outdir.mkdir()
            keep = outdir / "notes.md"
            keep.write_text("hand-written notes", encoding="utf-8")
            with _decoding_fails(RuntimeError("Invalid data found when processing input")), \
                 self.assertRaises(tr.TranscribeError):
                tr.transcribe(audio)
            self.assertTrue(outdir.is_dir())
            self.assertEqual(keep.read_text(encoding="utf-8"), "hand-written notes")

    def test_cli_decode_failure_exits_with_message_not_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "voice_note.ogg"
            audio.touch()
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(sys, "argv", ["scribe", "transcribe", str(audio)]), \
                 _decoding_fails(RuntimeError("Invalid data found when processing input")), \
                 contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                 self.assertRaises(SystemExit) as cm:
                cli.main()
        code = cm.exception.code
        self.assertIsInstance(code, str)  # sys.exit(message) -> nonzero exit, no traceback
        self.assertIn("voice_note.ogg", str(code))
        self.assertEqual(len(str(code).splitlines()), 1)  # one line, not a dumped traceback
        self.assertEqual(out.getvalue(), "")  # no transcript path claimed on failure


class CaptureDirCollisionTests(unittest.TestCase):
    """The derived <stem>/ dir must never be written into if it is a capture dir."""

    def test_stem_dir_holding_a_capture_track_is_rejected_before_model_load(self):
        for track in ("mic.wav", "remote.wav"):
            with self.subTest(track=track), tempfile.TemporaryDirectory() as tmp:
                audio = Path(tmp) / "standup.ogg"
                audio.touch()
                meeting = Path(tmp) / "standup"
                meeting.mkdir()
                (meeting / track).touch()
                existing = meeting / tr.TRANSCRIPT_TXT
                existing.write_text("[00:00:01] You: prior meeting\n", encoding="utf-8")
                loader = mock.MagicMock()
                with mock.patch.object(tr, "_load_model", loader), \
                     mock.patch.dict("os.environ", {}, clear=True), \
                     contextlib.redirect_stderr(io.StringIO()), \
                     self.assertRaises(tr.TranscribeError) as cm:
                    tr.transcribe(audio)
                self.assertIn(str(meeting), str(cm.exception))
                loader.assert_not_called()  # rejected before any model load
                # the captured meeting's artifacts survive untouched
                self.assertEqual(
                    existing.read_text(encoding="utf-8"),
                    "[00:00:01] You: prior meeting\n",
                )
                self.assertFalse((meeting / "standup.json").exists())
                self.assertFalse((meeting / tr.TRANSCRIPT_JSON).exists())

    def test_existing_non_capture_stem_dir_is_still_written_into(self):
        # only capture dirs are protected: an ordinary pre-existing stem dir keeps
        # the documented re-run overwrite semantics
        with tempfile.TemporaryDirectory() as tmp:
            outdir = Path(tmp) / "voice_note"
            outdir.mkdir()
            stray = outdir / "notes.md"
            stray.write_text("hand-written notes", encoding="utf-8")
            out, _, _ = _run_single(tmp, segs=[_seg(0.0, 1.0, "hello")])
            self.assertEqual(out, outdir / tr.TRANSCRIPT_TXT)
            self.assertEqual(out.read_text(encoding="utf-8"), "[00:00:00] Speaker: hello\n")
            self.assertTrue((outdir / "voice_note.json").exists())
            self.assertEqual(stray.read_text(encoding="utf-8"), "hand-written notes")


if __name__ == "__main__":
    unittest.main()
