"""Behavior tests for scribe.diarize (written before the implementation exists).

The diarization engine is never run for real: orchestration is driven through
the module-level seam ``_diarize_wav`` (patched to canned speaker turns) and
model acquisition through ``_ensure_models`` plus the ``SEGMENTATION_URL`` /
``EMBEDDING_URL`` constants (pointed at local ``file://`` fixtures). No
network, no audio, no third-party imports -- the suite stays green in the
dependency-free environment ``mise run test`` provides.

``scribe.transcribe`` is the oracle for the merged output format: diarize
rewrites ``transcript.txt`` / ``transcript.json`` in exactly the shape
``_merge`` + ``_format_transcript`` produce, so expected text is computed with
those helpers instead of hand-written strings.

Fixture design notes (why the numbers are what they are):
- In ``TWO_SPEAKER_TURNS`` cluster 0 appears FIRST and has the LOWER id but
  speaks far less than cluster 1, so "Them 1" belongs to cluster 1 -- this
  falsifies label-by-appearance and label-by-cluster-id orderings.
- Every surviving cluster clears the ~15 s auto-fold threshold under BOTH
  plausible speech metrics (raw turn time and owned-segment time), and the fold
  boundary is probed at 14 s (must fold) and 16 s (must survive), bracketing
  the approximate constant instead of guessing its exact value.
"""
import contextlib
import importlib
import inspect
import io
import json
import sys
import tarfile
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from scribe import diarize as dz
from scribe import transcribe as tr

# --- fixtures ----------------------------------------------------------------


def _turn(start, end, speaker):
    """One engine speech turn in the seam's output shape."""
    return {"start": float(start), "end": float(end), "speaker": speaker}


MIC_SEGS = [{"start": 18.0, "end": 19.2, "text": "Thanks, that answers it."}]

# Cluster 0 ("minor"): 19.5 s turn, 17.5 s of owned segments.
# Cluster 1 ("major"): 40.0 s turn, 37.0 s of owned segments.
MINOR_SEGS = [
    {"start": 0.5, "end": 8.0, "text": "I have a quick question about the rollout."},
    {"start": 9.0, "end": 19.0, "text": "Could you clarify the timeline for phase two?"},
]
MAJOR_SEGS = [
    {"start": 21.0, "end": 35.0, "text": "Sure, the rollout starts in March and runs six weeks."},
    {"start": 36.0, "end": 59.0, "text": "Phase two begins after the retrospective, early May."},
]
REMOTE_SEGS = MINOR_SEGS + MAJOR_SEGS
TWO_SPEAKER_TURNS = [_turn(0.0, 19.5, 0), _turn(20.0, 60.0, 1)]

# Three clusters; cluster 2 has only 5 s of speech (3 s of segments), so auto
# mode folds it while a forced speaker count keeps it.
THREE_CLUSTER_TURNS = [_turn(0.0, 30.0, 0), _turn(40.0, 60.0, 1), _turn(70.0, 75.0, 2)]
THREE_CLUSTER_REMOTE = [
    {"start": 1.0, "end": 29.0, "text": "Main update: the audit finished without findings."},
    {"start": 41.0, "end": 59.0, "text": "Deployment is scheduled for Thursday night."},
    {"start": 71.0, "end": 74.0, "text": "Sounds good."},
]


def _write_track(path, segments, language="en"):
    payload = {"language": language, "segments": segments}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _meeting(tmp, mic_segs=None, remote_segs=None, *, remote_wav=True):
    """A post-transcribe meeting dir: mic.json + remote.json + remote.wav."""
    mdir = Path(tmp) / "2026-07-29_100000"
    mdir.mkdir()
    if remote_wav:
        (mdir / "remote.wav").touch()
    _write_track(mdir / "mic.json", MIC_SEGS if mic_segs is None else mic_segs)
    _write_track(mdir / "remote.json", REMOTE_SEGS if remote_segs is None else remote_segs)
    return mdir


@contextlib.contextmanager
def _patched(turns=None, env=None, seam=None):
    """Engine + model-fetch seams patched out; env fully controlled; stderr muted."""
    if seam is None:
        seam = mock.MagicMock(return_value=list(turns or []))
    with mock.patch.object(dz, "_diarize_wav", seam), \
         mock.patch.object(dz, "_ensure_models", mock.MagicMock()), \
         mock.patch.dict("os.environ", dict(env or {}), clear=True), \
         contextlib.redirect_stderr(io.StringIO()):
        yield seam


def _run(mdir, *, turns=None, speakers=None, threshold=None, env=None):
    """Run diarize() against canned engine turns; return (result path, seam mock)."""
    with _patched(turns=turns, env=env) as seam:
        out = dz.diarize(mdir, speakers=speakers, threshold=threshold)
    return out, seam


def _read_json(mdir, name="transcript.json"):
    return json.loads((Path(mdir) / name).read_text(encoding="utf-8"))


def _labels_by_text(mdir):
    """Map segment text -> label from transcript.json (fixture texts are unique)."""
    return {s["text"]: s["label"] for s in _read_json(mdir)["segments"]}


def _scalars(obj):
    """All scalar leaves of a nested JSON structure."""
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _scalars(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _scalars(v)
    else:
        yield obj


def _turn_lists(obj):
    """All lists in a nested JSON structure whose items are turn-shaped dicts."""
    if isinstance(obj, list):
        if obj and all(isinstance(i, dict) and "start" in i and "end" in i for i in obj):
            yield obj
        for v in obj:
            yield from _turn_lists(v)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _turn_lists(v)


# --- module surface ----------------------------------------------------------


class ModuleSurfaceTests(unittest.TestCase):
    """The package exposes diarize()/DiarizeError with a stdlib-only import."""

    def test_diarize_error_is_a_runtime_error_subclass(self):
        self.assertTrue(issubclass(dz.DiarizeError, RuntimeError))

    def test_diarize_signature_has_optional_meeting_dir_and_keyword_only_options(self):
        params = inspect.signature(dz.diarize).parameters
        self.assertIsNone(params["meeting_dir"].default)
        self.assertEqual(params["meeting_dir"].kind,
                         inspect.Parameter.POSITIONAL_OR_KEYWORD)
        for name in ("speakers", "threshold"):
            self.assertEqual(params[name].kind, inspect.Parameter.KEYWORD_ONLY, name)
            self.assertIsNone(params[name].default, name)

    def test_module_imports_without_engine_dependencies(self):
        # A fresh import must succeed even when the engine deps cannot be
        # imported at all: the default suite runs in a dependency-free venv.
        with mock.patch.dict(sys.modules, {"sherpa_onnx": None, "soundfile": None}):
            sys.modules.pop("scribe.diarize", None)  # patch.dict restores it on exit
            mod = importlib.import_module("scribe.diarize")
            self.assertTrue(callable(mod.diarize))


# --- multi-speaker relabeling -------------------------------------------------


class MultiSpeakerRelabelTests(unittest.TestCase):
    """Two diarized remote speakers split "Them" into "Them 1"/"Them 2"."""

    def test_two_speaker_remote_track_is_relabeled_them_1_and_them_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            out, seam = _run(mdir, turns=TWO_SPEAKER_TURNS)

            self.assertEqual(out, mdir / "transcript.txt")
            self.assertEqual(Path(seam.call_args[0][0]), mdir / "remote.wav")

            expected = tr._format_transcript(tr._merge([
                ("You", MIC_SEGS), ("Them 1", MAJOR_SEGS), ("Them 2", MINOR_SEGS),
            ]))
            self.assertEqual(out.read_text(encoding="utf-8"), expected)

    def test_them_1_is_the_remote_speaker_with_most_speaking_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            _run(mdir, turns=TWO_SPEAKER_TURNS)
            labels = _labels_by_text(mdir)
        # cluster 1 speaks most -> Them 1, despite appearing later with a higher id
        for seg in MAJOR_SEGS:
            self.assertEqual(labels[seg["text"]], "Them 1")
        for seg in MINOR_SEGS:
            self.assertEqual(labels[seg["text"]], "Them 2")
        self.assertEqual(labels[MIC_SEGS[0]["text"]], "You")

    def test_transcript_json_segments_keep_the_merged_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            _run(mdir, turns=TWO_SPEAKER_TURNS)
            data = _read_json(mdir)
        expected = tr._merge([
            ("You", MIC_SEGS), ("Them 1", MAJOR_SEGS), ("Them 2", MINOR_SEGS),
        ])
        self.assertEqual(data["segments"], expected)


# --- segment preservation ------------------------------------------------------

# Cluster ids deliberately unordered in time; the orphan segment [70, 71] is
# nearest to cluster 0's turn (gap 5 s vs 30 s) -- which is the LESSER speaker,
# so "nearest" cannot be confused with "biggest".
ORPHAN_TURNS = [_turn(0.0, 40.0, 1), _turn(45.0, 65.0, 0)]
ORPHAN_REMOTE = [
    {"start": 1.0, "end": 39.0, "text": "The migration plan covers all three services."},
    {"start": 46.0, "end": 64.0, "text": "Staging first, then production a week later."},
    {"start": 70.0, "end": 71.0, "text": "Right."},
]


class SegmentPreservationTests(unittest.TestCase):
    def test_every_remote_segment_survives_exactly_once_with_text_and_times_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp, remote_segs=ORPHAN_REMOTE)
            _run(mdir, turns=ORPHAN_TURNS)
            data = _read_json(mdir)
        got = sorted((s["start"], s["end"], s["text"])
                     for s in data["segments"] if s["label"] != "You")
        want = sorted((s["start"], s["end"], s["text"]) for s in ORPHAN_REMOTE)
        self.assertEqual(got, want)

    def test_segment_overlapping_no_turn_goes_to_temporally_nearest_speaker(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp, remote_segs=ORPHAN_REMOTE)
            _run(mdir, turns=ORPHAN_TURNS)
            labels = _labels_by_text(mdir)
        self.assertEqual(labels["The migration plan covers all three services."], "Them 1")
        self.assertEqual(labels["Right."], "Them 2")  # nearest = cluster 0, the minor speaker

    def test_orphan_segment_nearest_to_a_following_turn_gets_that_speaker(self):
        # The orphan sits BETWEEN turns, strictly closer to the FOLLOWING one
        # (gap 1 s forward vs 8 s back) -- a "previous speaker continues"
        # heuristic would mislabel it.
        turns = [_turn(0.0, 20.0, 0), _turn(30.0, 60.0, 1)]
        remote = [
            {"start": 1.0, "end": 19.0, "text": "Early block from the first speaker."},
            {"start": 28.0, "end": 29.0, "text": "Quick interjection."},
            {"start": 31.0, "end": 59.0, "text": "Late block from the second speaker."},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp, remote_segs=remote)
            _run(mdir, turns=turns)
            labels = _labels_by_text(mdir)
        # cluster 1 speaks most (30 s turn / 28 s owned) -> Them 1, and its turn
        # is the nearest labeled speech to the orphan
        self.assertEqual(labels["Quick interjection."], "Them 1")
        self.assertEqual(labels["Early block from the first speaker."], "Them 2")


# --- single-speaker fallback ----------------------------------------------------


class SingleSpeakerFallbackTests(unittest.TestCase):
    """One (or zero) owning speakers -> plain "Them", byte-identical to transcribe."""

    def test_single_owner_scenarios_produce_plain_them_and_transcribe_identical_text(self):
        cases = [
            ("engine_reports_one_speaker", REMOTE_SEGS, [_turn(0.0, 60.0, 0)]),
            ("engine_reports_no_speech", REMOTE_SEGS, []),
            ("remote_track_has_no_segments", [], list(TWO_SPEAKER_TURNS)),
        ]
        for name, remote, turns in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                mdir = _meeting(tmp, remote_segs=remote)
                out, _ = _run(mdir, turns=turns)

                merged = tr._merge([("You", MIC_SEGS), ("Them", remote)])
                self.assertEqual(out, mdir / "transcript.txt")
                self.assertEqual(out.read_bytes(),
                                 tr._format_transcript(merged).encode("utf-8"))

                data = _read_json(mdir)
                self.assertEqual(data["segments"], merged)
                self.assertTrue(set(data) - {"segments"},
                                "diarized marker key missing from transcript.json")


# --- auto-mode fold filter (~15 s) ----------------------------------------------


class AutoFoldTests(unittest.TestCase):
    """Speakers with < ~15 s of speech get no label in auto mode; forced N bypasses."""

    MAJOR_TURN = _turn(0.0, 30.0, 0)
    MAJOR_SEG = {"start": 1.0, "end": 29.0,
                 "text": "Main update: the audit finished without findings."}

    def test_speaker_with_14s_of_speech_is_folded_leaving_plain_them(self):
        remote = [self.MAJOR_SEG, {"start": 40.5, "end": 53.5, "text": "Small note from me."}]
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp, remote_segs=remote)
            out, _ = _run(mdir, turns=[self.MAJOR_TURN, _turn(40.0, 54.0, 1)])  # 14.0 s
            text = out.read_text(encoding="utf-8")
        expected = tr._format_transcript(tr._merge([("You", MIC_SEGS), ("Them", remote)]))
        self.assertEqual(text, expected)
        self.assertNotIn("Them 1", text)

    def test_speaker_with_16s_of_speech_keeps_its_own_label(self):
        remote = [self.MAJOR_SEG, {"start": 40.0, "end": 56.0, "text": "Small note from me."}]
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp, remote_segs=remote)
            _run(mdir, turns=[self.MAJOR_TURN, _turn(40.0, 56.0, 1)])  # 16.0 s
            labels = _labels_by_text(mdir)
        self.assertEqual(labels[self.MAJOR_SEG["text"]], "Them 1")
        self.assertEqual(labels["Small note from me."], "Them 2")

    def test_folded_speaker_segments_are_absorbed_by_nearest_surviving_speaker(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp, remote_segs=THREE_CLUSTER_REMOTE)
            out, _ = _run(mdir, turns=THREE_CLUSTER_TURNS)
            labels = _labels_by_text(mdir)
            text = out.read_text(encoding="utf-8")
        remote_labels = {v for k, v in labels.items() if v != "You"}
        self.assertEqual(remote_labels, {"Them 1", "Them 2"})
        self.assertNotIn("Them 3", text)
        # cluster 2's speech is not dropped; nearest surviving turn is cluster 1's
        self.assertEqual(labels["Sounds good."], "Them 2")

    def test_forced_speaker_count_bypasses_the_min_speech_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp, remote_segs=THREE_CLUSTER_REMOTE)
            _, seam = _run(mdir, turns=THREE_CLUSTER_TURNS, speakers=3)
            labels = _labels_by_text(mdir)
        self.assertEqual(seam.call_args.kwargs["num_clusters"], 3)
        self.assertEqual(labels["Sounds good."], "Them 3")  # 5 s speaker keeps its label


# --- forced speaker counts -------------------------------------------------------


class ForcedSpeakersTests(unittest.TestCase):
    def test_surplus_forced_clusters_own_no_segments_and_show_no_labels(self):
        turns = [
            _turn(0.0, 30.0, 0), _turn(40.0, 60.0, 1),
            # surplus clusters: turns overlap no transcribed segment
            _turn(100.0, 100.5, 2), _turn(101.0, 101.5, 3), _turn(102.0, 102.5, 4),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp, remote_segs=THREE_CLUSTER_REMOTE[:2])
            out, seam = _run(mdir, turns=turns, speakers=5)
            text = out.read_text(encoding="utf-8")
        self.assertEqual(seam.call_args.kwargs["num_clusters"], 5)
        self.assertIn("Them 1", text)
        self.assertIn("Them 2", text)
        for absent in ("Them 3", "Them 4", "Them 5"):
            self.assertNotIn(absent, text)

    def test_engine_failure_surfaces_as_diarize_error(self):
        boom = mock.MagicMock(
            side_effect=dz.DiarizeError("requested 9 speakers, audio has fewer"))
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            with _patched(seam=boom), self.assertRaises(dz.DiarizeError):
                dz.diarize(mdir, speakers=9)

    def test_speakers_zero_raises_diarize_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            with _patched(turns=TWO_SPEAKER_TURNS), self.assertRaises(dz.DiarizeError):
                dz.diarize(mdir, speakers=0)

    def test_speakers_one_is_valid_and_forwarded_to_the_engine(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            out, seam = _run(mdir, turns=[_turn(0.0, 60.0, 0)], speakers=1)
            text = out.read_text(encoding="utf-8")
        self.assertEqual(seam.call_args.kwargs["num_clusters"], 1)
        self.assertIn("] Them:", text)
        self.assertNotIn("Them 1", text)


# --- diarized marker in transcript.json -------------------------------------------


class MarkerTests(unittest.TestCase):
    def test_transcript_json_gains_top_level_marker_absent_from_plain_transcribe(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            _run(mdir, turns=TWO_SPEAKER_TURNS)
            data = _read_json(mdir)
        # transcribe writes {"segments": ...} only; diarize must be distinguishable
        self.assertTrue(set(data) - {"segments"})

    def test_marker_echoes_threshold_speaker_count_and_model_identifiers(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            _run(mdir, turns=TWO_SPEAKER_TURNS, speakers=2, threshold=0.615)
            data = _read_json(mdir)
        marker = {k: v for k, v in data.items() if k != "segments"}
        self.assertTrue(marker)
        self.assertIn("0.615", json.dumps(marker))  # threshold used
        leaves = list(_scalars(marker))
        self.assertTrue(
            any(v == 2 or v == "2" for v in leaves if not isinstance(v, bool)),
            f"speaker count 2 not echoed in marker: {marker}")
        # model identifiers: one string leaf must reference each model
        strings = [v.lower() for v in leaves if isinstance(v, str)]
        self.assertTrue(
            any("segmentation" in s for s in strings),
            f"no segmentation model identifier in marker: {marker}")
        self.assertTrue(
            any("campplus" in s for s in strings),
            f"no embedding model identifier in marker: {marker}")


# --- diarization.json --------------------------------------------------------------


class DiarizationJsonTests(unittest.TestCase):
    def test_diarization_json_records_parameters_raw_turns_and_label_mapping(self):
        # cluster 2's 2.5 s turn is filtered out, so its distinctive timestamp
        # can only appear via the RAW engine turns.
        turns = [_turn(0.0, 30.0, 0), _turn(40.0, 60.0, 1), _turn(123.25, 125.75, 2)]
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp, remote_segs=THREE_CLUSTER_REMOTE[:2])
            _run(mdir, turns=turns, threshold=0.55)
            path = mdir / "diarization.json"
            self.assertTrue(path.exists(), "diarization.json not written")
            blob = path.read_text(encoding="utf-8")
            data = json.loads(blob)  # must be valid JSON
        self.assertIn("123.25", blob)  # raw engine turns
        self.assertIn("0.55", blob)    # parameters used
        self.assertIn("Them 1", blob)  # cluster-to-label mapping
        # post-filter turns: some turn-shaped list must equal exactly the
        # SURVIVING turn set, i.e. exclude the folded 123.25 turn (schema-
        # agnostic: matched on (start, end) pairs, wherever the list lives)
        surviving = {(0.0, 30.0), (40.0, 60.0)}
        self.assertTrue(
            any({(t["start"], t["end"]) for t in lst} == surviving
                for lst in _turn_lists(data)),
            f"no post-filter turn list matching {surviving} in diarization.json: {blob}")


# --- determinism and input purity ----------------------------------------------------


class DeterminismTests(unittest.TestCase):
    def test_rerun_is_identical_ignores_stale_transcript_and_leaves_inputs_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            (mdir / "transcript.txt").write_text("GARBAGE LEFTOVER\n", encoding="utf-8")
            mic_before = (mdir / "mic.json").read_bytes()
            remote_before = (mdir / "remote.json").read_bytes()

            out1, _ = _run(mdir, turns=TWO_SPEAKER_TURNS)
            txt1 = out1.read_bytes()
            json1 = (mdir / "transcript.json").read_bytes()

            out2, _ = _run(mdir, turns=TWO_SPEAKER_TURNS)
            self.assertEqual(out2.read_bytes(), txt1)
            self.assertEqual((mdir / "transcript.json").read_bytes(), json1)

            self.assertNotIn(b"GARBAGE", txt1)
            self.assertEqual((mdir / "mic.json").read_bytes(), mic_before)
            self.assertEqual((mdir / "remote.json").read_bytes(), remote_before)


# --- threshold and speakers resolution --------------------------------------------------


class ThresholdResolutionTests(unittest.TestCase):
    """flag > SCRIBE_DIARIZE_THRESHOLD env > 0.65 default, observed at the seam."""

    def _threshold_passed(self, *, flag=None, env=None):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            _, seam = _run(mdir, turns=TWO_SPEAKER_TURNS, threshold=flag, env=env)
        return seam.call_args.kwargs["threshold"]

    def test_explicit_threshold_flag_beats_env(self):
        got = self._threshold_passed(flag=0.3, env={"SCRIBE_DIARIZE_THRESHOLD": "0.9"})
        self.assertAlmostEqual(got, 0.3)

    def test_env_threshold_used_when_no_flag(self):
        got = self._threshold_passed(env={"SCRIBE_DIARIZE_THRESHOLD": "0.8"})
        self.assertAlmostEqual(got, 0.8)

    def test_default_is_0_65_when_env_unset_empty_or_whitespace(self):
        for env in (None, {"SCRIBE_DIARIZE_THRESHOLD": ""},
                    {"SCRIBE_DIARIZE_THRESHOLD": "   "}):
            with self.subTest(env=env):
                self.assertAlmostEqual(self._threshold_passed(env=env), 0.65)

    def test_non_numeric_env_threshold_raises_diarize_error_with_clear_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            with _patched(turns=TWO_SPEAKER_TURNS,
                          env={"SCRIBE_DIARIZE_THRESHOLD": "warm"}), \
                 self.assertRaises(dz.DiarizeError) as cm:
                dz.diarize(mdir)
        msg = str(cm.exception)
        self.assertTrue("warm" in msg or "SCRIBE_DIARIZE_THRESHOLD" in msg, msg)


# --- input validation and meeting selection ------------------------------------------------


class InputSelectionTests(unittest.TestCase):
    def test_missing_mic_json_raises_pointing_to_scribe_transcribe(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            (mdir / "mic.json").unlink()
            with _patched(), self.assertRaises(dz.DiarizeError) as cm:
                dz.diarize(mdir)
        self.assertIn("scribe transcribe", str(cm.exception))

    def test_missing_remote_json_raises_pointing_to_scribe_transcribe(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            (mdir / "remote.json").unlink()
            with _patched(), self.assertRaises(dz.DiarizeError) as cm:
                dz.diarize(mdir)
        self.assertIn("scribe transcribe", str(cm.exception))

    def test_missing_meeting_dir_raises_naming_the_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "2026-01-01_090000"
            with _patched(), self.assertRaises(dz.DiarizeError) as cm:
                dz.diarize(missing)
        self.assertIn(missing.name, str(cm.exception))

    def test_missing_remote_wav_raises_naming_the_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp, remote_wav=False)
            with _patched(), self.assertRaises(dz.DiarizeError) as cm:
                dz.diarize(mdir)
        self.assertIn("remote.wav", str(cm.exception))

    def test_none_meeting_dir_selects_latest_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = Path(tmp) / "recordings"
            rec.mkdir()
            (rec / "2026-01-01_000000").mkdir()  # older decoy, no inputs
            latest = rec / "2026-07-29_093000"
            latest.mkdir()
            (latest / "remote.wav").touch()
            _write_track(latest / "mic.json", MIC_SEGS)
            _write_track(latest / "remote.json", REMOTE_SEGS)

            out, _ = _run(None, turns=TWO_SPEAKER_TURNS,
                          env={"SCRIBE_RECORDINGS_DIR": str(rec)})
            self.assertEqual(out, latest / "transcript.txt")

    def test_none_meeting_dir_with_no_recordings_raises_diarize_error(self):
        with tempfile.TemporaryDirectory() as tmp, \
             _patched(env={"SCRIBE_RECORDINGS_DIR": tmp}), \
             self.assertRaises(dz.DiarizeError):
            dz.diarize(None)


# --- engine seam import guard ------------------------------------------------------


class SeamImportGuardTests(unittest.TestCase):
    def test_missing_engine_deps_raise_diarize_error_mentioning_mise_run_dev(self):
        # sys.modules[name] = None makes `import sherpa_onnx` / `import soundfile`
        # raise ImportError (same pattern as test_transcribe.LoadModelTests).
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "remote.wav"
            wav.touch()
            with mock.patch.dict(sys.modules, {"sherpa_onnx": None, "soundfile": None}), \
                 mock.patch.dict("os.environ", {"SCRIBE_MODELS_DIR": tmp}), \
                 mock.patch.object(dz, "_ensure_models", mock.MagicMock()), \
                 self.assertRaises(dz.DiarizeError) as cm:
                dz._diarize_wav(wav, num_clusters=1, threshold=0.65)
        self.assertIn("mise run dev", str(cm.exception))


# --- model acquisition ---------------------------------------------------------------


SEG_FINAL = Path("sherpa-onnx-pyannote-segmentation-3-0") / "model.onnx"
EMB_FINAL = Path("3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx")
SEG_PAYLOAD = b"SEGMENTATION-ONNX-BYTES"
EMB_PAYLOAD = b"EMBEDDING-ONNX-BYTES"


def _model_fixtures(tmp):
    """Local downloads for both models, served over file:// URLs.

    The segmentation archive mirrors the real layout: a tar.bz2 whose relevant
    member name ends with /model.onnx, plus a decoy member.
    """
    src = tmp / "src"
    src.mkdir()
    (src / "model.onnx").write_bytes(SEG_PAYLOAD)
    (src / "README.md").write_bytes(b"decoy member, not a model")
    archive = tmp / "seg.tar.bz2"
    with tarfile.open(archive, "w:bz2") as tf:
        tf.add(src / "README.md",
               arcname="sherpa-onnx-pyannote-segmentation-3-0/README.md")
        tf.add(src / "model.onnx",
               arcname="sherpa-onnx-pyannote-segmentation-3-0/model.onnx")
    emb = tmp / "emb.onnx"
    emb.write_bytes(EMB_PAYLOAD)
    return archive.as_uri(), emb.as_uri()


@contextlib.contextmanager
def _models_env(models, seg_url, emb_url):
    with mock.patch.object(dz, "SEGMENTATION_URL", seg_url), \
         mock.patch.object(dz, "EMBEDDING_URL", emb_url), \
         mock.patch.dict("os.environ", {"SCRIBE_MODELS_DIR": str(models)}), \
         contextlib.redirect_stderr(io.StringIO()):
        yield


class EnsureModelsTests(unittest.TestCase):
    def test_first_use_fetches_and_extracts_both_models_into_models_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            seg_url, emb_url = _model_fixtures(tmp)
            models = tmp / "models"  # does not exist yet: first use creates it
            with _models_env(models, seg_url, emb_url):
                dz._ensure_models()
            self.assertEqual((models / SEG_FINAL).read_bytes(), SEG_PAYLOAD)
            self.assertEqual((models / EMB_FINAL).read_bytes(), EMB_PAYLOAD)

    def test_present_model_files_are_never_refetched(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            models = tmp / "models"
            (models / SEG_FINAL).parent.mkdir(parents=True)
            (models / SEG_FINAL).write_bytes(b"cached segmentation")
            (models / EMB_FINAL).write_bytes(b"cached embedding")
            # any fetch attempt would fail loudly: the URLs point at nothing
            dead_seg = (tmp / "gone.tar.bz2").as_uri()
            dead_emb = (tmp / "gone.onnx").as_uri()
            with _models_env(models, dead_seg, dead_emb):
                dz._ensure_models()
            self.assertEqual((models / SEG_FINAL).read_bytes(), b"cached segmentation")
            self.assertEqual((models / EMB_FINAL).read_bytes(), b"cached embedding")

    def test_failed_fetch_raises_leaves_no_partial_file_and_a_rerun_recovers(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            seg_url, emb_url = _model_fixtures(tmp)
            models = tmp / "models"
            dead_emb = (tmp / "gone.onnx").as_uri()

            with _models_env(models, seg_url, dead_emb), \
                 self.assertRaises(dz.DiarizeError):
                dz._ensure_models()
            self.assertFalse((models / EMB_FINAL).exists(),
                             "failed fetch left a file at the final model path")

            with _models_env(models, seg_url, emb_url):
                dz._ensure_models()
            self.assertEqual((models / SEG_FINAL).read_bytes(), SEG_PAYLOAD)
            self.assertEqual((models / EMB_FINAL).read_bytes(), EMB_PAYLOAD)

    def test_corrupt_archive_raises_and_leaves_no_final_model_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _, emb_url = _model_fixtures(tmp)
            corrupt = tmp / "corrupt.tar.bz2"
            corrupt.write_bytes(b"this is not a bzip2 tarball")
            models = tmp / "models"

            with _models_env(models, corrupt.as_uri(), emb_url), \
                 self.assertRaises(dz.DiarizeError):
                dz._ensure_models()
            self.assertFalse((models / SEG_FINAL).exists(),
                             "failed extraction left a file at the final model path")


# --- engine wiring through the real seam ----------------------------------------------

# The real _diarize_wav runs against a permissive fake sherpa_onnx: any
# config/construction/call chain succeeds (MagicMock), while the observables the
# stage checks are pinned on EVERY node -- sample_rate is a real 16000 (matching
# what fake soundfile.read reports for the WAV) and iterating any node (or any
# list-returning result method) yields the canned two-speaker turns. This stays
# agnostic about the exact sherpa_onnx API path the implementation takes.

_ENGINE_TURNS = [
    types.SimpleNamespace(start=0.0, end=19.5, speaker=0),
    types.SimpleNamespace(start=20.0, end=60.0, speaker=1),
]


class _EngineNode(mock.MagicMock):
    """Permissive sherpa_onnx stand-in; every node exposes the pinned observables."""

    def _get_child_mock(self, /, **kw):
        child = super()._get_child_mock(**kw)
        name = kw.get("_new_name") or ""
        if isinstance(child, _EngineNode) and not name.startswith("_"):
            child._configure_node()
        return child

    def _configure_node(self):
        self.sample_rate = 16000
        self.__iter__.return_value = list(_ENGINE_TURNS)


class _FailingEngineNode(_EngineNode):
    """Like _EngineNode, but processing fails: process() calls and result
    iteration raise a raw RuntimeError, which diarize() must translate."""

    def _get_child_mock(self, /, **kw):
        child = super()._get_child_mock(**kw)
        if isinstance(child, _EngineNode) and kw.get("_new_name") == "process":
            child.side_effect = RuntimeError("boom")
        return child

    def _configure_node(self):
        self.sample_rate = 16000
        self.__iter__.side_effect = RuntimeError("boom")


@contextlib.contextmanager
def _real_engine_env(tmp, node_cls):
    """diarize() runs its REAL seam and model fetch: fake sherpa_onnx/soundfile
    modules in sys.modules, URL constants on file:// fixtures, models in tmp."""
    seg_url, emb_url = _model_fixtures(tmp)
    models = tmp / "models"
    engine = node_cls(name="sherpa_onnx")
    engine._configure_node()
    audio = mock.MagicMock(name="audio_samples")
    soundfile = mock.MagicMock(name="soundfile")
    soundfile.read.return_value = (audio, 16000)
    with mock.patch.dict(sys.modules, {"sherpa_onnx": engine, "soundfile": soundfile}), \
         mock.patch.object(dz, "SEGMENTATION_URL", seg_url), \
         mock.patch.object(dz, "EMBEDDING_URL", emb_url), \
         mock.patch.dict("os.environ", {"SCRIBE_MODELS_DIR": str(models)}), \
         contextlib.redirect_stderr(io.StringIO()):
        yield models


class EngineWiringTests(unittest.TestCase):
    """diarize() itself must invoke model acquisition and the engine seam."""

    def test_diarize_with_real_seam_fetches_models_and_writes_transcript(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            mdir = _meeting(tmp)
            with _real_engine_env(tmp, _EngineNode) as models:
                out = dz.diarize(mdir)
            self.assertEqual((models / SEG_FINAL).read_bytes(), SEG_PAYLOAD)
            self.assertEqual((models / EMB_FINAL).read_bytes(), EMB_PAYLOAD)
            self.assertEqual(out, mdir / "transcript.txt")
            self.assertTrue(out.read_text(encoding="utf-8").strip(),
                            "transcript.txt missing or empty")
            self.assertTrue((mdir / "transcript.json").exists())

    def test_engine_exception_inside_processing_surfaces_as_diarize_error(self):
        # DiarizeError subclasses RuntimeError, so a raw RuntimeError("boom")
        # escaping untranslated would NOT satisfy this assertion.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            mdir = _meeting(tmp)
            with _real_engine_env(tmp, _FailingEngineNode), \
                 self.assertRaises(dz.DiarizeError):
                dz.diarize(mdir)


# --- status output -------------------------------------------------------------------


class StatusOutputTests(unittest.TestCase):
    def test_progress_goes_to_stderr_and_stdout_stays_clean(self):
        err, out_stream = io.StringIO(), io.StringIO()
        seam = mock.MagicMock(return_value=list(TWO_SPEAKER_TURNS))
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            with mock.patch.object(dz, "_diarize_wav", seam), \
                 mock.patch.object(dz, "_ensure_models", mock.MagicMock()), \
                 mock.patch.dict("os.environ", {}, clear=True), \
                 contextlib.redirect_stderr(err), contextlib.redirect_stdout(out_stream):
                dz.diarize(mdir)
        self.assertTrue(err.getvalue().strip(), "expected progress/status on stderr")
        # shared stage style: a closing "<Artifact> -> <path>" line on stderr
        # (transcribe and summarize both do this)
        self.assertIn(f"-> {mdir / 'transcript.txt'}", err.getvalue())
        self.assertEqual(out_stream.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
