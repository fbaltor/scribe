"""Real-audio end-to-end tests for scribe.transcribe.

Runs the *actual* faster-whisper pipeline on a tiny committed clip (~12s, two
speakers, Portuguese) sliced from a real meeting -- so it exercises model load,
per-track inference, language auto-detection, and the timestamp merge for real.
Both input modes are covered: the captured meeting dir, and one lone audio file
(the voice-note path). The latter re-encodes the same clip to **Ogg/Opus** at
run time -- WhatsApp's container -- so the compressed-codec decode the feature
exists for is actually exercised, without committing another audio file.

It's slow and needs the faster-whisper dependency + a one-time model download,
so it is OPT-IN. The default suite (`python -m unittest` / `mise run test`)
skips it. Run it explicitly:

    mise run test-e2e
    # or: SCRIBE_E2E=1 python -m unittest tests.test_transcribe_e2e -v

It uses the `tiny` model on purpose: this checks the *plumbing*, not accuracy,
so the smallest/fastest model is enough.
"""
import importlib.util
import json
import os
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from scribe import transcribe as tr

FIXTURE = Path(__file__).parent / "fixtures" / "meeting"
_HAS_FASTER_WHISPER = importlib.util.find_spec("faster_whisper") is not None
_E2E_ENABLED = os.environ.get("SCRIBE_E2E") == "1"
_LINE = re.compile(r"^\[\d{2}:\d{2}:\d{2}\] (You|Them): .+")
_SPEAKER_LINE = re.compile(r"^\[\d{2}:\d{2}:\d{2}\] Speaker: .+")


def _has_opus_encoder() -> bool:
    """Whether the installed ``av`` build can *encode* Opus (production only decodes).

    Probed separately so a missing encoder is the only thing that skips the
    test: any other failure inside ``_encode_ogg_opus`` must surface as a real
    failure rather than a silent skip that would test nothing.
    """
    import av.codec

    try:
        av.codec.Codec("libopus", "w")  # "w" = encoder specifically
    except Exception:  # noqa: BLE001 - any failure to resolve it means "cannot encode"
        return False
    return True


def _encode_ogg_opus(src_wav: Path, dst: Path) -> None:
    """Re-encode ``src_wav`` into Ogg/Opus at 48 kHz mono (raises if unavailable).

    ``av`` ships with faster-whisper (it is what decodes audio inside it), so
    this needs no extra dependency -- but it is imported lazily, here, to keep
    the default stdlib-only suite importable with zero third-party packages.
    Opus only accepts 48 kHz and fixed frame sizes, hence the resampler + FIFO.
    """
    import av
    import av.audio.fifo

    resampler = av.AudioResampler(format="s16", layout="mono", rate=48000)
    fifo = av.audio.fifo.AudioFifo()
    with av.open(str(src_wav)) as src, av.open(str(dst), "w", format="ogg") as out:
        stream = out.add_stream("libopus", rate=48000)
        stream.layout = "mono"
        size = stream.frame_size or 960
        for frame in src.decode(audio=0):
            for res in resampler.resample(frame):
                res.pts = None
                fifo.write(res)
                chunk = fifo.read(size)
                while chunk is not None:
                    for packet in stream.encode(chunk):
                        out.mux(packet)
                    chunk = fifo.read(size)
        tail = fifo.read()
        if tail is not None:
            for packet in stream.encode(tail):
                out.mux(packet)
        for packet in stream.encode(None):  # flush
            out.mux(packet)


@unittest.skipUnless(_E2E_ENABLED, "set SCRIBE_E2E=1 to run the real-audio e2e")
@unittest.skipUnless(_HAS_FASTER_WHISPER, "faster-whisper is not installed")
class TranscribeE2ETests(unittest.TestCase):
    def setUp(self):
        # transcribe() writes outputs into the meeting dir; copy the fixture to a
        # tmp dir so the committed clip stays pristine.
        self._tmp = tempfile.TemporaryDirectory()
        self.meeting = Path(self._tmp.name) / "meeting"
        shutil.copytree(FIXTURE, self.meeting)

    def tearDown(self):
        self._tmp.cleanup()

    def test_real_audio_produces_merged_two_speaker_transcript(self):
        out = tr.transcribe(self.meeting, model="tiny")
        self.assertEqual(out, self.meeting / tr.TRANSCRIPT_TXT)

        # per-track JSON: parses, has a detected language and at least one segment
        for name in ("mic.json", "remote.json"):
            data = json.loads((self.meeting / name).read_text(encoding="utf-8"))
            self.assertTrue(data["language"], f"{name} has no detected language")
            self.assertGreater(len(data["segments"]), 0, f"{name} has no segments")

        # merged transcript: non-empty, both speakers present, time-ordered
        merged = json.loads(
            (self.meeting / tr.TRANSCRIPT_JSON).read_text(encoding="utf-8")
        )["segments"]
        self.assertEqual({s["label"] for s in merged}, {"You", "Them"})
        starts = [s["start"] for s in merged]
        self.assertEqual(starts, sorted(starts), "segments not ordered by start time")

        # every transcript line matches `[hh:mm:ss] <Label>: <text>`
        lines = out.read_text(encoding="utf-8").splitlines()
        self.assertTrue(lines)
        for line in lines:
            self.assertRegex(line, _LINE)


@unittest.skipUnless(_E2E_ENABLED, "set SCRIBE_E2E=1 to run the real-audio e2e")
@unittest.skipUnless(_HAS_FASTER_WHISPER, "faster-whisper is not installed")
class TranscribeSingleFileE2ETests(unittest.TestCase):
    def setUp(self):
        # A compressed Ogg/Opus file under a non-meeting name: covers both the
        # WhatsApp-style codec and the fact that the mode keys off the path
        # being a file, not off track naming. Built in a tmp dir because
        # transcribe() writes its output dir as a sibling of the audio.
        self._tmp = tempfile.TemporaryDirectory()
        self.audio = Path(self._tmp.name) / "voice_note.opus"
        if not _has_opus_encoder():
            self.skipTest("the installed av build has no libopus encoder")
        _encode_ogg_opus(FIXTURE / "mic.wav", self.audio)

    def tearDown(self):
        self._tmp.cleanup()

    def test_real_audio_single_file_produces_speaker_labeled_transcript(self):
        out = tr.transcribe(self.audio, model="tiny")
        outdir = self.audio.parent / "voice_note"
        self.assertEqual(out, outdir / tr.TRANSCRIPT_TXT)

        # per-file JSON: parses, has a detected language and at least one segment
        # (>=1 segment also proves the Opus stream really decoded)
        data = json.loads((outdir / "voice_note.json").read_text(encoding="utf-8"))
        self.assertTrue(data["language"], "voice_note.json has no detected language")
        self.assertGreater(len(data["segments"]), 0, "voice_note.json has no segments")

        # merged transcript: one speaker throughout, time-ordered
        merged = json.loads(
            (outdir / tr.TRANSCRIPT_JSON).read_text(encoding="utf-8")
        )["segments"]
        self.assertEqual({s["label"] for s in merged}, {"Speaker"})
        starts = [s["start"] for s in merged]
        self.assertEqual(starts, sorted(starts), "segments not ordered by start time")

        # every transcript line matches `[hh:mm:ss] Speaker: <text>`
        lines = out.read_text(encoding="utf-8").splitlines()
        self.assertTrue(lines)
        for line in lines:
            self.assertRegex(line, _SPEAKER_LINE)


if __name__ == "__main__":
    unittest.main()
