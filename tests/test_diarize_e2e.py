"""Real-model end-to-end test for scribe.diarize.

Runs the *actual* sherpa-onnx pipeline (pyannote segmentation + CAM++
embeddings) on a known 4-speaker sample recording, so it exercises model
download, real inference, cluster labeling, and the transcript rewrite for
real. Like the transcribe e2e, this checks the *plumbing*, not accuracy.

It's slow (~15-25 s inference after the one-time ~35 MB model + 3.6 MB WAV
download) and needs the sherpa-onnx dependency, so it is OPT-IN. The default
suite (`python -m unittest` / `mise run test`) skips it. Run it explicitly:

    SCRIBE_E2E=1 python -m unittest tests.test_diarize_e2e -v

The sample has 4 ground-truth speakers and diarize() is forced to speakers=4,
which makes the cluster count deterministic on this clean recording. The WAV
is cached under models_dir() (gitignored) next to the model files; nothing is
ever written into tests/fixtures/. The per-track JSONs are fabricated ("x"
texts on a 2-second grid): diarize() reads audio only for speaker turns --
transcript text always comes from the JSONs, never from the audio.
"""
import importlib.util
import json
import os
import re
import shutil
import tempfile
import unittest
import urllib.request
import wave
from pathlib import Path

from scribe import diarize as dz

_HAS_SHERPA_ONNX = importlib.util.find_spec("sherpa_onnx") is not None
_E2E_ENABLED = os.environ.get("SCRIBE_E2E") == "1"
_LINE = re.compile(r"^\[\d{2}:\d{2}:\d{2}\] (You|Them \d+): .+")
_THEM_N = re.compile(r"^Them \d+$")

# 1.9 min, 16 kHz mono, ground truth 4 speakers (sherpa-onnx's own
# speaker-segmentation sample set).
SAMPLE_WAV_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-segmentation-models/0-four-speakers-zh.wav"
)


def _turn_lists(obj):
    """All non-empty lists of turn-shaped dicts (start/end keys) in a JSON tree."""
    if isinstance(obj, list):
        if obj and all(isinstance(i, dict) and "start" in i and "end" in i for i in obj):
            yield obj
        for v in obj:
            yield from _turn_lists(v)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _turn_lists(v)


@unittest.skipUnless(_E2E_ENABLED, "set SCRIBE_E2E=1 to run the real-model e2e")
@unittest.skipUnless(_HAS_SHERPA_ONNX, "sherpa-onnx is not installed")
class DiarizeE2ETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Cache the sample WAV alongside the model weights (gitignored); a
        # .part download that gets interrupted never poisons the cache.
        cache = dz.models_dir()
        cache.mkdir(parents=True, exist_ok=True)
        cls.sample = cache / "0-four-speakers-zh.wav"
        if not cls.sample.exists():
            part = cls.sample.with_name(cls.sample.name + ".part")
            urllib.request.urlretrieve(SAMPLE_WAV_URL, part)
            part.replace(cls.sample)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.meeting = Path(self._tmp.name) / "meeting"
        self.meeting.mkdir()
        shutil.copy(self.sample, self.meeting / "remote.wav")

        with wave.open(str(self.sample), "rb") as w:
            duration = w.getnframes() / w.getframerate()
        mic = {"language": "en",
               "segments": [{"start": 0.0, "end": 1.0, "text": "hi"}]}
        remote = {"language": "zh", "segments": [
            {"start": float(s), "end": float(min(s + 2.0, duration)), "text": "x"}
            for s in range(0, int(duration), 2)
        ]}
        (self.meeting / "mic.json").write_text(json.dumps(mic), encoding="utf-8")
        (self.meeting / "remote.json").write_text(json.dumps(remote), encoding="utf-8")
        self.remote_count = len(remote["segments"])

    def tearDown(self):
        self._tmp.cleanup()

    def test_real_four_speaker_audio_produces_multi_speaker_transcript(self):
        out = dz.diarize(self.meeting, speakers=4)
        self.assertEqual(out, self.meeting / dz.TRANSCRIPT_TXT)

        # transcript.txt is well-formed: every line is `[hh:mm:ss] Label: text`
        lines = out.read_text(encoding="utf-8").splitlines()
        self.assertTrue(lines)
        for line in lines:
            self.assertRegex(line, _LINE)

        merged = json.loads(
            (self.meeting / dz.TRANSCRIPT_JSON).read_text(encoding="utf-8")
        )["segments"]

        # every remote segment survives and carries a numbered "Them N" label
        remote_labels = [s["label"] for s in merged if s["text"] == "x"]
        self.assertEqual(len(remote_labels), self.remote_count)
        for label in remote_labels:
            self.assertRegex(label, _THEM_N)
        # real diarization split the remote side into at least two speakers
        self.assertGreaterEqual(len(set(remote_labels)), 2, sorted(set(remote_labels)))

        # the mic segment is untouched by diarization
        self.assertEqual([s["label"] for s in merged if s["text"] == "hi"], ["You"])

        # diarization.json exists and records non-empty turns
        record = json.loads(
            (self.meeting / dz.DIARIZATION_JSON).read_text(encoding="utf-8")
        )
        self.assertTrue(any(_turn_lists(record)),
                        "no non-empty turn list in diarization.json")


if __name__ == "__main__":
    unittest.main()
