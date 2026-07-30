"""Behavior tests for scribe.reconcile (written before the implementation exists).

No network, no real subprocess: ``scribe.reconcile.subprocess.run`` is patched in
every test that would otherwise shell out to the ``claude`` CLI (the seam
``tests/test_summarize.py`` already uses). Meeting dirs are built by hand in
``tempfile.TemporaryDirectory`` -- this stage reads ``transcript.json`` only, so
no audio, per-track JSON, models dir or recordings dir is needed.

``scribe.transcribe._merge`` / ``_format_transcript`` are the oracle for the
merged transcript format (diarize renders through them too), so expected
``transcript.txt`` content is computed, never hand-written.

Fixture design notes (why the numbers are what they are):
- Four remote labels with DISTINCT speaking times (30/25/20/10 s) and distinct
  segment counts (2/3/5/3), each count deliberately different from its own label
  number so a stats assertion for "Them N" can never be satisfied vacuously by
  the digit in the label itself.
- The merge scenarios are chosen so renumbering is falsifiable: SIMPLE moves
  Them 3 -> "Them 2", TIEBREAK creates an exact 30 s tie whose resolution
  (previous number, lower first) is the only thing separating two orderings, and
  CHAIN resolves A->B->C onto C's group.
"""
import ast
import contextlib
import inspect
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from scribe import reconcile as rc
from scribe import transcribe as tr

# --- fixture -----------------------------------------------------------------

# (label, duration) in chronological order; segments are laid out on a 0.5 s grid.
TIMELINE = [
    ("You", 5.0),
    ("Them 1", 20.0),
    ("Them 2", 10.0),
    ("Them 3", 3.0),
    ("Them 1", 10.0),
    ("Them 2", 10.0),
    ("Them 3", 3.0),
    ("Them 4", 4.0),
    ("Them 2", 5.0),
    ("Them 3", 3.0),
    ("Them 4", 3.0),
    ("Them 3", 3.0),
    ("Them 4", 3.0),
    ("Them 3", 3.0),
]

# label -> (total speaking seconds, segment count) for the fixture as diarize left it
STATS = {"Them 1": (30.0, 2), "Them 2": (25.0, 3), "Them 3": (15.0, 5), "Them 4": (10.0, 3)}

# a realistic `diarized` marker, as scribe/diarize.py writes it
DIARIZED = {
    "num_clusters": -1,
    "threshold": 0.65,
    "min_cluster_seconds": 15.0,
    "segmentation_model": "sherpa-onnx-pyannote-segmentation-3-0",
    "embedding_model": "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
}

RATIONALE = "Them 2 echoes Them 1's cadence and finishes the same thought."


def _fixture_segments():
    """The canonical diarized segment list (merged shape, ordered by start)."""
    segs, cursor = [], 0.0
    for i, (label, dur) in enumerate(TIMELINE):
        segs.append({"start": cursor, "end": cursor + dur,
                     "label": label, "text": f"seg{i:02d}"})
        cursor += dur + 0.5
    return segs


SEGMENTS = _fixture_segments()

# Merge scenarios: provider mapping -> expected original-label -> final-label.
SIMPLE_MERGES = {"Them 2": "Them 1"}
SIMPLE_FINAL = {"Them 1": "Them 1", "Them 2": "Them 1",
                "Them 3": "Them 2", "Them 4": "Them 3"}
# Two groups tie at 40 s: {Them 1, Them 4} surviving as "Them 4" and {Them 2,
# Them 3} surviving as "Them 2". The "Them 4" group is formed FIRST (Them 1 is
# processed first), so ordering by speaking time alone -- a stable sort -- would
# hand it "Them 1"; only the previous-number tiebreak (2 before 4) promotes the
# "Them 2" group. Verified non-vacuous by mutation: deleting the tiebreak rule
# from a reference implementation fails this scenario.
TIEBREAK_MERGES = {"Them 1": "Them 4", "Them 3": "Them 2"}
TIEBREAK_FINAL = {"Them 1": "Them 2", "Them 2": "Them 1",
                  "Them 3": "Them 1", "Them 4": "Them 2"}
CHAIN_MERGES = {"Them 1": "Them 2", "Them 2": "Them 3"}
CHAIN_FINAL = {"Them 1": "Them 1", "Them 2": "Them 1",
               "Them 3": "Them 1", "Them 4": "Them 2"}
COLLAPSE_MERGES = {"Them 2": "Them 1", "Them 3": "Them 1", "Them 4": "Them 1"}
COLLAPSE_FINAL = {label: "Them" for label in STATS}
IDENTITY_FINAL = {label: label for label in STATS}


def _meeting(tmp, segments=None, *, diarized=DIARIZED, name="2026-07-29_140000"):
    """A post-diarize meeting dir: transcript.json (+ its rendered transcript.txt)."""
    segs = SEGMENTS if segments is None else segments
    mdir = Path(tmp) / name
    mdir.mkdir()
    payload = {"segments": segs}
    if diarized is not None:
        payload["diarized"] = diarized
    (mdir / "transcript.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (mdir / "transcript.txt").write_text(
        tr._format_transcript(segs), encoding="utf-8")
    return mdir


def _expected_text(final_by_orig, segments=None):
    """transcript.txt as the shared oracle renders it under a relabeling."""
    groups = {}
    for seg in (SEGMENTS if segments is None else segments):
        label = seg["label"] if seg["label"] == "You" else final_by_orig[seg["label"]]
        groups.setdefault(label, []).append(
            {"start": seg["start"], "end": seg["end"], "text": seg["text"]})
    return tr._format_transcript(tr._merge(list(groups.items())))


def _run_result(returncode=0, stdout="", stderr=""):
    """Stand-in for a completed ``subprocess.run`` (attribute access)."""
    return types.SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


def _response(merges, rationale=RATIONALE):
    return json.dumps({"merges": merges, "rationale": rationale})


def _env(**overrides):
    """Fully controlled environment (host SCRIBE_* vars never leak in)."""
    return mock.patch.dict(os.environ, overrides, clear=True)


@contextlib.contextmanager
def _provider(stdout="", run=None):
    """Patch the provider seam; yields the mock plus captured stderr/stdout."""
    run = run or mock.MagicMock(return_value=_run_result(stdout=stdout))
    err, out = io.StringIO(), io.StringIO()
    with mock.patch.object(rc.subprocess, "run", run), \
         contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
        yield types.SimpleNamespace(run=run, err=err, out=out)


def _reconcile(mdir, *, merges=None, rationale=RATIONALE, stdout=None, run=None,
               env=None, **kwargs):
    """Run reconcile() against a canned provider reply; return (path, ctx)."""
    reply = stdout if stdout is not None else _response(merges or {}, rationale)
    with _env(**(env or {})), _provider(stdout=reply, run=run) as ctx:
        out = rc.reconcile(mdir, **kwargs)
    return out, ctx


def _read(mdir, name="transcript.json"):
    return json.loads((Path(mdir) / name).read_text(encoding="utf-8"))


def _labels_by_text(mdir):
    return {s["text"]: s["label"] for s in _read(mdir)["segments"]}


def _snapshot(mdir):
    """Every file in the dir as bytes -- for "nothing was modified" assertions."""
    return {p.name: p.read_bytes() for p in sorted(Path(mdir).iterdir()) if p.is_file()}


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


def _scalar_paths(obj, prefix=()):
    """(path, value) for every scalar leaf; path is its sequence of keys/indices.

    Lets a test target the slot a value lives in -- rather than "some leaf
    somewhere equals X" -- without knowing the key names.
    """
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _scalar_paths(v, prefix + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _scalar_paths(v, prefix + (i,))
    else:
        yield prefix, obj


def _dicts(obj):
    """Every dict node in a nested JSON structure."""
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _dicts(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _dicts(v)


_LABEL_RE = re.compile(r"^(You|Them|Them \d+)$")


def _label_stat_blocks(record):
    """Dicts keyed purely by speaker labels whose values are not labels.

    That is: a per-label statistics block, and never a label->label mapping
    (the raw merges object), whose values are strings.
    """
    for d in _dicts(record):
        keys = list(d)
        if (keys
                and all(isinstance(k, str) and _LABEL_RE.match(k) for k in keys)
                and any(k.startswith("Them") for k in keys)
                and all(not isinstance(v, str) for v in d.values())):
            yield d


def _them_seconds(block):
    """Total remote speaking seconds in a statistics block.

    Seconds are the float leaves (segment counts are ints); `You` is excluded so
    the total is comparable whether or not a block reports the mic track.
    """
    return sum(v for k, entry in block.items() if k.startswith("Them")
               for v in _scalars(entry) if isinstance(v, float))


def _has_label_mapping(node, expected):
    """True if some dict in NODE maps the Them labels exactly as EXPECTED does."""
    for d in _dicts(node):
        if not all(isinstance(v, str) for v in d.values()):
            continue
        them = {k: v for k, v in d.items() if isinstance(k, str) and k.startswith("Them")}
        if them and them == expected:
            return True
    return False


def _stat_line(doc, label):
    """The composed document's non-transcript line reporting LABEL's statistics.

    Returns the line with the label text blanked out, so an assertion about
    "Them 2 has 3 segments" can never be satisfied by the 2 inside the label.
    """
    for line in doc.splitlines():
        if line.lstrip().startswith("["):  # a `[hh:mm:ss] Label: text` transcript line
            continue
        if label in line:
            rest = line.replace(label, " ")
            if re.search(r"\d", rest):
                return rest
    return None


def _prompt_sent(run):
    """The instruction prompt passed to the CLI as the -p argument."""
    argv = run.call_args[0][0]
    return argv[argv.index("-p") + 1]


def _doc_sent(run):
    """The composed document piped to the CLI on stdin."""
    return run.call_args.kwargs["input"]


# --- module surface ----------------------------------------------------------


class ModuleSurfaceTests(unittest.TestCase):
    def test_reconcile_error_is_a_runtime_error_subclass(self):
        self.assertTrue(issubclass(rc.ReconcileError, RuntimeError))

    def test_reconcile_signature_has_optional_dir_and_keyword_only_options(self):
        params = inspect.signature(rc.reconcile).parameters
        self.assertIsNone(params["meeting_dir"].default)
        self.assertEqual(params["meeting_dir"].kind,
                         inspect.Parameter.POSITIONAL_OR_KEYWORD)
        for name in ("speakers", "provider", "model", "prompt"):
            self.assertEqual(params[name].kind, inspect.Parameter.KEYWORD_ONLY, name)
            self.assertIsNone(params[name].default, name)

    def test_module_imports_only_stdlib_and_scribe(self):
        source_path = inspect.getsourcefile(rc)
        if source_path is None:  # self.fail() is NoReturn: also narrows the type
            self.fail("scribe.reconcile has no source file on disk")
        source = Path(source_path).read_text(encoding="utf-8")
        roots = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                roots |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and not node.level:
                roots.add((node.module or "").split(".")[0])
        allowed = set(sys.stdlib_module_names) | {"scribe", "__future__"}
        self.assertEqual(roots - allowed, set())


# --- relabeling ---------------------------------------------------------------


class RelabelTests(unittest.TestCase):
    """A valid merge mapping rewrites both transcript files with merged labels."""

    def test_merged_labels_are_renumbered_by_speaking_time_and_returns_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            out, _ = _reconcile(mdir, merges=SIMPLE_MERGES)

            self.assertEqual(out, mdir / "transcript.txt")
            self.assertEqual(out.read_text(encoding="utf-8"),
                             _expected_text(SIMPLE_FINAL))
            labels = _labels_by_text(mdir)
        for seg in SEGMENTS:
            expected = ("You" if seg["label"] == "You" else SIMPLE_FINAL[seg["label"]])
            self.assertEqual(labels[seg["text"]], expected, seg["text"])

    def test_equal_speaking_time_breaks_tie_on_lower_previous_label_number(self):
        # {Them 1, Them 4} and {Them 2, Them 3} both total 40 s; the first group
        # is formed first, so a stable sort on speaking time alone would give it
        # "Them 1". The previous-number tiebreak (2 before 4) must win instead.
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            out, _ = _reconcile(mdir, merges=TIEBREAK_MERGES)
            self.assertEqual(out.read_text(encoding="utf-8"),
                             _expected_text(TIEBREAK_FINAL))
            labels = _labels_by_text(mdir)
        self.assertEqual(labels["seg02"], "Them 1")   # Them 2's group wins the tie
        self.assertEqual(labels["seg03"], "Them 1")   # Them 3 merged into it
        self.assertEqual(labels["seg01"], "Them 2")   # Them 1's group demoted
        self.assertEqual(labels["seg07"], "Them 2")   # Them 4 merged into it

    def test_transcript_json_segments_match_the_shared_merge_oracle(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            _reconcile(mdir, merges=SIMPLE_MERGES)
            segments = _read(mdir)["segments"]
        groups = {}
        for seg in SEGMENTS:
            label = seg["label"] if seg["label"] == "You" else SIMPLE_FINAL[seg["label"]]
            groups.setdefault(label, []).append(
                {"start": seg["start"], "end": seg["end"], "text": seg["text"]})
        self.assertEqual(segments, tr._merge(list(groups.items())))

    def test_every_segment_survives_once_with_text_and_timestamps_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            _reconcile(mdir, merges=SIMPLE_MERGES)
            segments = _read(mdir)["segments"]
        self.assertEqual(
            sorted((s["start"], s["end"], s["text"]) for s in segments),
            sorted((s["start"], s["end"], s["text"]) for s in SEGMENTS))

    def test_you_segments_are_never_relabeled(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            _reconcile(mdir, merges=COLLAPSE_MERGES)  # most aggressive merge
            labels = _labels_by_text(mdir)
        you_texts = [s["text"] for s in SEGMENTS if s["label"] == "You"]
        self.assertTrue(you_texts)
        for text in you_texts:
            self.assertEqual(labels[text], "You")

    def test_collapsing_to_one_remote_speaker_uses_plain_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            out, _ = _reconcile(mdir, merges=COLLAPSE_MERGES)
            text = out.read_text(encoding="utf-8")
            labels = _labels_by_text(mdir)
        self.assertEqual(text, _expected_text(COLLAPSE_FINAL))
        self.assertNotIn("Them 1", text)
        remote = {v for k, v in labels.items() if v != "You"}
        self.assertEqual(remote, {"Them"})

    def test_acyclic_chain_resolves_onto_the_final_target(self):
        # Them 1 -> Them 2 -> Them 3: all three end under Them 3's group, which
        # (75 s) becomes "Them 1"; the untouched Them 4 becomes "Them 2".
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            out, _ = _reconcile(mdir, merges=CHAIN_MERGES)
            self.assertEqual(out.read_text(encoding="utf-8"),
                             _expected_text(CHAIN_FINAL))
            labels = _labels_by_text(mdir)
        self.assertEqual(labels["seg01"], labels["seg03"])  # Them 1 with Them 3
        self.assertEqual(labels["seg01"], labels["seg02"])  # Them 2 too
        self.assertEqual(labels["seg01"], "Them 1")
        self.assertEqual(labels["seg07"], "Them 2")         # Them 4 renumbered


class EmptyMergesTests(unittest.TestCase):
    """An empty mapping is a successful no-op run that is still recorded."""

    def test_empty_merges_leaves_transcript_byte_identical_but_records_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            before_txt = (mdir / "transcript.txt").read_bytes()
            out, _ = _reconcile(mdir, merges={})

            self.assertEqual(out.read_bytes(), before_txt)
            data = _read(mdir)
            self.assertEqual(data["segments"], SEGMENTS)
            self.assertEqual(data["diarized"], DIARIZED)
            self.assertIn("reconciled", data)
            self.assertTrue((mdir / "reconciliation.json").exists(),
                            "reconciliation.json not written for an empty-merge run")


# --- the reconciled marker ------------------------------------------------------


class MarkerTests(unittest.TestCase):
    def test_marker_records_provider_model_hint_and_full_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            _reconcile(mdir, merges=SIMPLE_MERGES, model="sonnet-x", speakers=3)
            data = _read(mdir)
        self.assertEqual(data["diarized"], DIARIZED, "diarized marker not preserved")
        marker = data["reconciled"]
        leaves = list(_scalars(marker))
        self.assertIn("claude-code", leaves)
        self.assertIn("sonnet-x", leaves)
        self.assertIn(3, [v for v in leaves if not isinstance(v, bool)])
        self.assertTrue(_has_label_mapping(marker, SIMPLE_FINAL),
                        f"no complete original->final mapping in marker: {marker}")

    def test_absent_speakers_hint_is_null_in_the_same_slot_that_holds_it(self):
        # Differential: whichever slot carries the hint in a speakers=2 run must
        # carry null (not a missing key, not another sentinel) in a run without.
        with tempfile.TemporaryDirectory() as tmp:
            hinted_dir = _meeting(tmp, name="2026-07-29_140000")
            plain_dir = _meeting(tmp, name="2026-07-29_150000")
            _reconcile(hinted_dir, merges=SIMPLE_MERGES, speakers=2)
            _reconcile(plain_dir, merges=SIMPLE_MERGES)
            hinted = dict(_scalar_paths(_read(hinted_dir)["reconciled"]))
            plain = dict(_scalar_paths(_read(plain_dir)["reconciled"]))

        slots = [p for p, v in hinted.items() if v == 2 and not isinstance(v, bool)]
        self.assertTrue(slots, f"speakers=2 is not recorded in the marker: {hinted}")
        self.assertTrue(
            any(p in plain and plain[p] is None for p in slots),
            f"no hint slot {slots} holds null without speakers: {plain}")

    def test_rerun_replaces_params_and_composes_mapping_back_to_diarize_labels(self):
        # run 1 merges Them 2 into Them 1 (Them 3 -> "Them 2", Them 4 -> "Them 3");
        # run 2 then merges the CURRENT "Them 2" into "Them 3", so the original
        # Them 3 and Them 4 must both end up mapped to the final "Them 2".
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            _reconcile(mdir, merges=SIMPLE_MERGES)
            _reconcile(mdir, merges={"Them 2": "Them 3"},
                       model="opus-y", speakers=2)
            data = _read(mdir)
            labels = _labels_by_text(mdir)

        marker = data["reconciled"]
        leaves = list(_scalars(marker))
        self.assertIn("opus-y", leaves)                                  # latest run
        self.assertNotIn("sonnet-x", leaves)
        self.assertIn(2, [v for v in leaves if not isinstance(v, bool)])  # latest hint
        composed = {"Them 1": "Them 1", "Them 2": "Them 1",
                    "Them 3": "Them 2", "Them 4": "Them 2"}
        self.assertTrue(_has_label_mapping(marker, composed),
                        f"mapping did not compose across runs: {marker}")
        # and the composed mapping matches where the segments actually landed
        for seg in SEGMENTS:
            if seg["label"] != "You":
                self.assertEqual(labels[seg["text"]], composed[seg["label"]], seg["text"])


# --- reconciliation.json ----------------------------------------------------------


class ReconciliationJsonTests(unittest.TestCase):
    def test_records_params_before_after_stats_raw_mapping_and_rationale(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            _reconcile(mdir, merges=SIMPLE_MERGES, model="sonnet-x", speakers=3)
            record = _read(mdir, "reconciliation.json")

        leaves = list(_scalars(record))
        self.assertIn("claude-code", leaves)
        self.assertIn("sonnet-x", leaves)
        self.assertIn(3, [v for v in leaves if not isinstance(v, bool)])
        self.assertIn(RATIONALE, leaves, "model rationale not recorded")
        self.assertTrue(any(d == SIMPLE_MERGES for d in _dicts(record)),
                        "raw mapping not recorded exactly as returned")

        # per-label stats BEFORE: the four diarize labels with their own numbers
        before = [d for d in _dicts(record)
                  if set(d) >= set(STATS) and "Them 4" in d]
        self.assertTrue(before, f"no before-stats block keyed by label: {record}")
        self.assertTrue(
            any(30.0 in list(_scalars(d["Them 1"])) and 2 in list(_scalars(d["Them 1"]))
                for d in before),
            "before-stats lack Them 1's 30.0 s / 2 segments")
        # per-label stats AFTER: three labels, Them 1 now carrying the merged totals
        after = [d for d in _dicts(record)
                 if set(d) >= {"Them 1", "Them 2", "Them 3"} and "Them 4" not in d]
        self.assertTrue(after, f"no after-stats block keyed by final label: {record}")
        self.assertTrue(
            any(55.0 in list(_scalars(d["Them 1"])) and 5 in list(_scalars(d["Them 1"]))
                for d in after),
            "after-stats lack the merged Them 1 (55.0 s / 5 segments)")
        # merging relabels speech, it never adds or removes any
        self.assertEqual(_them_seconds(after[0]), _them_seconds(before[0]))

    def test_collapse_to_plain_them_still_records_after_statistics(self):
        # The collapse path yields the bare label "Them", not "Them N"; its
        # statistics must survive that, since it is the most aggressive merge.
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            _reconcile(mdir, merges=COLLAPSE_MERGES)
            record = _read(mdir, "reconciliation.json")

        blocks = list(_label_stat_blocks(record))
        before = [b for b in blocks if "Them 4" in b]
        after = [b for b in blocks if "Them" in b]
        self.assertTrue(before, f"no before-stats block: {record}")
        self.assertTrue(after, f"no after-stats for the collapsed speaker: {record}")

        total_seconds = sum(secs for secs, _ in STATS.values())     # 80.0
        total_segments = sum(count for _, count in STATS.values())  # 13
        entry = list(_scalars(after[0]["Them"]))
        self.assertIn(total_seconds, entry)
        self.assertIn(total_segments, entry)
        # speaking time is conserved across the merge
        self.assertEqual(_them_seconds(after[0]), _them_seconds(before[0]))
        self.assertEqual(_them_seconds(after[0]), total_seconds)

    def test_describes_only_the_most_recent_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            _reconcile(mdir, merges=SIMPLE_MERGES, rationale="FIRST RUN REASONING")
            _reconcile(mdir, merges={}, rationale="SECOND RUN REASONING")
            record = _read(mdir, "reconciliation.json")
        leaves = list(_scalars(record))
        self.assertIn("SECOND RUN REASONING", leaves)
        self.assertNotIn("FIRST RUN REASONING", leaves)


# --- the document sent to the provider ---------------------------------------------


class ProviderInputTests(unittest.TestCase):
    def test_document_carries_per_label_stats_and_the_full_transcript(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            transcript = (mdir / "transcript.txt").read_text(encoding="utf-8")
            _, ctx = _reconcile(mdir, merges=SIMPLE_MERGES)
            doc = _doc_sent(ctx.run)

        self.assertIn(transcript.strip(), doc)
        for label, (seconds, count) in STATS.items():
            rest = _stat_line(doc, label)
            if rest is None:  # self.fail() is NoReturn: also narrows the type
                self.fail(f"no statistics line for {label}: {doc}")
            self.assertRegex(rest, rf"\b{int(seconds)}(\.\d+)?\b",
                             f"{label}: {seconds}s missing from {rest!r}")
            self.assertRegex(rest, rf"(?<![\d.]){count}(?![\d.])",
                             f"{label}: segment count {count} missing from {rest!r}")

    def test_speaker_hint_line_appears_only_when_speakers_is_given(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            _, without = _reconcile(mdir, merges={})
            _, with_hint = _reconcile(mdir, merges={}, speakers=4)
            plain = set(_doc_sent(without.run).splitlines())
            hinted = set(_doc_sent(with_hint.run).splitlines())

        extra = hinted - plain
        self.assertEqual(plain - hinted, set(),
                         "the hintless document has lines the hinted one lacks")
        self.assertTrue(extra, "speakers=4 added no hint line to the document")
        self.assertTrue(any("4" in line for line in extra),
                        f"no line mentions the hinted count: {extra}")


class PromptResolutionTests(unittest.TestCase):
    """Prompt precedence: flag (literal) > SCRIBE_RECONCILE_PROMPT (file) > default."""

    def test_flag_literal_wins_over_env_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            pf = Path(tmp) / "p.txt"
            pf.write_text("FROM FILE", encoding="utf-8")
            _, ctx = _reconcile(mdir, merges={}, prompt="LITERAL FLAG",
                                env={"SCRIBE_RECONCILE_PROMPT": str(pf)})
        self.assertEqual(_prompt_sent(ctx.run), "LITERAL FLAG")

    def test_env_file_contents_used_when_no_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            pf = Path(tmp) / "p.txt"
            pf.write_text("PROMPT FROM FILE", encoding="utf-8")
            _, ctx = _reconcile(mdir, merges={},
                                env={"SCRIBE_RECONCILE_PROMPT": str(pf)})
        self.assertEqual(_prompt_sent(ctx.run), "PROMPT FROM FILE")

    def test_blank_prompt_env_falls_back_to_the_built_in_default(self):
        # a whitespace-only path is unset, not an unreadable file
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            _, default = _reconcile(mdir, merges={})
            builtin = _prompt_sent(default.run)
            for value in ("", "   "):
                with self.subTest(env=repr(value)):
                    _, ctx = _reconcile(mdir, merges={},
                                        env={"SCRIBE_RECONCILE_PROMPT": value})
                    self.assertEqual(_prompt_sent(ctx.run), builtin)

    def test_unreadable_prompt_file_raises_reconcile_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            missing = str(Path(tmp) / "nope.txt")
            with _env(SCRIBE_RECONCILE_PROMPT=missing), \
                 _provider(stdout=_response({})), \
                 self.assertRaises(rc.ReconcileError):
                rc.reconcile(mdir)

    def test_default_prompt_demands_strict_json_merge_only_and_existing_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            _, ctx = _reconcile(mdir, merges={})
            prompt = _prompt_sent(ctx.run)
        low = prompt.lower()
        self.assertIn("json", low)                       # strict JSON only
        self.assertIn("merges", low)                     # required shape
        self.assertIn("rationale", low)
        self.assertIn("split", low)                      # merge only, never split
        self.assertIn("conservative", low)
        self.assertIn("empty", low)                      # empty merges is valid
        self.assertIn("you", low)                        # You must never appear
        self.assertIn("them", low)                       # only existing Them N labels


# --- provider / model resolution ------------------------------------------------------


class ProviderResolutionTests(unittest.TestCase):
    def _provider_recorded(self, *, flag=None, env=None):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            _reconcile(mdir, merges={}, provider=flag, env=env)
            return list(_scalars(_read(mdir)["reconciled"]))

    def test_default_provider_when_env_is_unset_empty_or_whitespace(self):
        # blank env counts as unset, as `scribe/diarize.py` already does
        for env in ({}, {"SCRIBE_RECONCILE_PROVIDER": ""},
                    {"SCRIBE_RECONCILE_PROVIDER": "   "}):
            with self.subTest(env=env):
                self.assertIn("claude-code", self._provider_recorded(env=env))

    def test_unknown_provider_from_flag_or_env_lists_available_providers(self):
        # Explicit call sites, not a **kwargs unpack: pyright checks an unpacked
        # dict[str, str] against every keyword-only parameter, which would forbid
        # any non-str annotation on the module's public signature.
        for source, env, call in (
            ("flag", {}, lambda mdir: rc.reconcile(mdir, provider="nope")),
            ("env", {"SCRIBE_RECONCILE_PROVIDER": "nope"}, lambda mdir: rc.reconcile(mdir)),
        ):
            with self.subTest(source=source, env=env), tempfile.TemporaryDirectory() as tmp:
                mdir = _meeting(tmp)
                before = _snapshot(mdir)
                with _env(**env), _provider(stdout=_response({})), \
                     self.assertRaises(rc.ReconcileError) as cm:
                    call(mdir)
                self.assertIn("claude-code", str(cm.exception))
                self.assertEqual(_snapshot(mdir), before)

    def test_model_flag_beats_env_and_blank_env_means_unset(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            _, flagged = _reconcile(mdir, merges={}, model="flag-m",
                                    env={"SCRIBE_RECONCILE_MODEL": "env-m"})
            self.assertEqual(_prompt_argv_model(flagged.run), "flag-m")

            _, envd = _reconcile(mdir, merges={},
                                 env={"SCRIBE_RECONCILE_MODEL": "env-m"})
            self.assertEqual(_prompt_argv_model(envd.run), "env-m")

            for env in ({}, {"SCRIBE_RECONCILE_MODEL": ""},
                        {"SCRIBE_RECONCILE_MODEL": "   "}):
                with self.subTest(env=env):
                    _, ctx = _reconcile(mdir, merges={}, env=env)
                    self.assertIsNone(_prompt_argv_model(ctx.run))
                    self.assertNotIn("--model", ctx.run.call_args[0][0])


def _prompt_argv_model(run):
    """The --model value in the CLI argv, or None when the flag is absent."""
    argv = run.call_args[0][0]
    return argv[argv.index("--model") + 1] if "--model" in argv else None


class SpeakersValidationTests(unittest.TestCase):
    def test_speakers_below_one_raises_reconcile_error(self):
        for value in (0, -1):
            with self.subTest(speakers=value), tempfile.TemporaryDirectory() as tmp:
                mdir = _meeting(tmp)
                before = _snapshot(mdir)
                with _env(), _provider(stdout=_response({})), \
                     self.assertRaises(rc.ReconcileError):
                    rc.reconcile(mdir, speakers=value)
                self.assertEqual(_snapshot(mdir), before)

    def test_speakers_one_is_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            _reconcile(mdir, merges={}, speakers=1)
            leaves = [v for v in _scalars(_read(mdir)["reconciled"])
                      if not isinstance(v, bool)]
        self.assertIn(1, leaves)


# --- the claude-code provider ----------------------------------------------------------


class ClaudeCodeProviderTests(unittest.TestCase):
    def test_invokes_claude_with_prompt_flag_model_and_document_on_stdin(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            _, ctx = _reconcile(mdir, merges={}, prompt="INSTRUCTION", model="m1")
            argv = ctx.run.call_args[0][0]
        self.assertEqual(argv[:3], ["claude", "-p", "INSTRUCTION"])
        self.assertEqual(argv[argv.index("--model") + 1], "m1")
        self.assertIn("input", ctx.run.call_args.kwargs)
        self.assertIn("Them 1", ctx.run.call_args.kwargs["input"])

    def test_provider_failures_each_raise_an_actionable_error_without_touching_files(self):
        # Each message must name ITS failure mode -- enough for a user to act on,
        # and enough to tell an actionable error from a stringified traceback.
        # Content, not phrasing: alternatives keep the wording free.
        cases = {
            "missing_binary": (
                mock.MagicMock(side_effect=FileNotFoundError("claude")),
                lambda low: "claude" in low
                and any(k in low for k in ("install", "not found", "path")),
                "name the claude CLI and how to get it",
            ),
            "timeout": (
                mock.MagicMock(
                    side_effect=subprocess.TimeoutExpired(cmd=["claude"], timeout=1)),
                lambda low: any(k in low for k in ("timed out", "timeout"))
                and re.search(r"\d", low) is not None,
                "say it timed out and after how long",
            ),
            "nonzero_exit": (
                mock.MagicMock(
                    return_value=_run_result(returncode=2, stderr="upstream boom")),
                lambda low: "upstream boom" in low,
                "surface the provider's own stderr",
            ),
            "empty_output": (
                mock.MagicMock(return_value=_run_result(stdout="   ")),
                lambda low: "empty" in low,
                "say the response was empty",
            ),
        }
        for name, (run, is_actionable, expectation) in cases.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                mdir = _meeting(tmp)
                before = _snapshot(mdir)
                with _env(), _provider(run=run), \
                     self.assertRaises(rc.ReconcileError) as cm:
                    rc.reconcile(mdir)
                msg = str(cm.exception)
                self.assertNotIn("Traceback", msg)
                self.assertTrue(is_actionable(msg.lower()),
                                f"{name}: message should {expectation}, got {msg!r}")
                self.assertEqual(_snapshot(mdir), before)


# --- response validation ------------------------------------------------------------------


class ResponseValidationTests(unittest.TestCase):
    """Bad responses raise ReconcileError and leave the meeting dir untouched."""

    BAD_RESPONSES = {
        "not_json": "I think Them 2 is Them 1, honestly.",
        "wrong_shape_missing_merges": json.dumps({"rationale": "nope"}),
        "wrong_shape_merges_not_object": json.dumps({"merges": ["Them 2"],
                                                     "rationale": "nope"}),
        "self_merge": _response({"Them 2": "Them 2"}),
        "cycle": _response({"Them 1": "Them 2", "Them 2": "Them 1"}),
        "invented_source": _response({"Them 9": "Them 1"}),
        "invented_target": _response({"Them 1": "Them 9"}),
        "you_as_source": _response({"You": "Them 1"}),
        "you_as_target": _response({"Them 1": "You"}),
        # the tolerance is ONE fence: a second wrapping layer is not unwrapped
        "double_fence": "```json\n```json\n" + _response(SIMPLE_MERGES) + "\n```\n```",
        "unterminated_fence": "```json\n" + _response(SIMPLE_MERGES),
    }

    def test_invalid_responses_raise_and_modify_no_file(self):
        for name, stdout in self.BAD_RESPONSES.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                mdir = _meeting(tmp)
                before = _snapshot(mdir)
                with _env(), _provider(stdout=stdout), \
                     self.assertRaises(rc.ReconcileError):
                    rc.reconcile(mdir)
                self.assertEqual(_snapshot(mdir), before, f"{name} modified the dir")
                self.assertFalse((mdir / "reconciliation.json").exists(), name)

    def test_single_markdown_code_fence_is_tolerated(self):
        fenced = f"```json\n{_response(SIMPLE_MERGES)}\n```"
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            out, _ = _reconcile(mdir, stdout=fenced)
            self.assertEqual(out.read_text(encoding="utf-8"),
                             _expected_text(SIMPLE_FINAL))


# --- nothing to reconcile ---------------------------------------------------------------------


class NothingToReconcileTests(unittest.TestCase):
    """Fewer than two distinct Them N labels: succeed, touch nothing, call nobody."""

    PLAIN = [{"start": 0.0, "end": 5.0, "label": "You", "text": "a"},
             {"start": 6.0, "end": 12.0, "label": "Them", "text": "b"}]
    SINGLE = [{"start": 0.0, "end": 5.0, "label": "You", "text": "a"},
              {"start": 6.0, "end": 12.0, "label": "Them 1", "text": "b"}]

    def test_single_remote_label_returns_path_without_provider_or_writes(self):
        for name, segments in (("plain_them", self.PLAIN), ("single_them_1", self.SINGLE)):
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                mdir = _meeting(tmp, segments=segments)
                before = _snapshot(mdir)
                run = mock.MagicMock(return_value=_run_result(stdout=_response({})))
                with _env(), _provider(run=run) as ctx:
                    out = rc.reconcile(mdir)

                self.assertEqual(out, mdir / "transcript.txt")
                run.assert_not_called()
                self.assertEqual(_snapshot(mdir), before)
                self.assertFalse((mdir / "reconciliation.json").exists())
                self.assertIn("nothing", ctx.err.getvalue().lower())


# --- input validation and meeting selection -------------------------------------------------------


class InputSelectionTests(unittest.TestCase):
    def test_missing_transcript_json_raises_pointing_at_earlier_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp) / "2026-07-29_140000"
            mdir.mkdir()
            with _env(), _provider(stdout=_response({})), \
                 self.assertRaises(rc.ReconcileError) as cm:
                rc.reconcile(mdir)
        self.assertIn("transcri", str(cm.exception).lower())

    def test_transcript_without_diarized_marker_raises_mentioning_scribe_diarize(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp, diarized=None)
            before = _snapshot(mdir)
            with _env(), _provider(stdout=_response({})), \
                 self.assertRaises(rc.ReconcileError) as cm:
                rc.reconcile(mdir)
            self.assertEqual(_snapshot(mdir), before)
        self.assertIn("scribe diarize", str(cm.exception))

    def test_missing_meeting_dir_raises_naming_the_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "2026-01-01_090000"
            with _env(), _provider(stdout=_response({})), \
                 self.assertRaises(rc.ReconcileError) as cm:
                rc.reconcile(missing)
        self.assertIn(missing.name, str(cm.exception))

    def test_none_meeting_dir_selects_latest_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = Path(tmp) / "recordings"
            rec.mkdir()
            (rec / "2026-01-01_000000").mkdir()  # older decoy, no transcript
            latest = _meeting(rec, name="2026-07-29_150000")
            out, _ = _reconcile(None, merges=SIMPLE_MERGES,
                                env={"SCRIBE_RECORDINGS_DIR": str(rec)})
            self.assertEqual(out, latest / "transcript.txt")

    def test_none_meeting_dir_with_no_recordings_raises(self):
        with tempfile.TemporaryDirectory() as tmp, \
             _env(SCRIBE_RECORDINGS_DIR=tmp), \
             _provider(stdout=_response({})), \
             self.assertRaises(rc.ReconcileError):
            rc.reconcile(None)


# --- status output --------------------------------------------------------------------------------


class StatusOutputTests(unittest.TestCase):
    def test_progress_and_merge_summary_go_to_stderr_leaving_stdout_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _meeting(tmp)
            _, ctx = _reconcile(mdir, merges=SIMPLE_MERGES)
            err, out = ctx.err.getvalue(), ctx.out.getvalue()
        self.assertTrue(err.strip(), "expected progress/status on stderr")
        self.assertIn(f"-> {mdir / 'transcript.txt'}", err)
        self.assertIn("merg", err.lower(), "no merge summary on stderr")
        self.assertEqual(out, "")


if __name__ == "__main__":
    unittest.main()
