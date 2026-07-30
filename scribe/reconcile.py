"""LLM reconciliation of over-split speaker labels.

An optional stage between `diarize` and `summarize`. Acoustic diarization on
compressed meeting audio tends to over-split: one real person shows up as
several ``Them N`` labels. Text carries the complementary evidence -- a
question is not answered by its asker, one "I" finishes a thought across a
label boundary -- so the two stages compose: run ``diarize`` at a *lower*
threshold so it errs toward over-splitting, then let this stage merge
semantically.

The asymmetry is deliberate and structural: an LLM can tell that two labels are
one person, but it can never *split* a label (the text holds no boundary
evidence inside one). So the model is asked for **only a merge mapping** --
never transcript text. That is the hallucination guard: the mapping is
validated mechanically against the labels actually present, and the transcript
is re-rendered from the original segments with relabeled speakers, so the model
cannot rewrite a single word of what was said.

Provider-agnostic like `summarize`: the default ``claude-code`` provider shells
out to the Claude Code CLI (``claude -p``) -- no API key, no extra dependency.

Privacy note: only the *text* transcript is sent to the provider; the audio
never leaves the box.

Reads ``transcript.json`` only (never ``transcript.txt``), and writes into the
meeting dir:

  reconciliation.json  params, per-label stats before/after, mapping, rationale
  transcript.txt       re-rendered with merged labels
  transcript.json      structured mirror + top-level "reconciled" marker
"""
from __future__ import annotations

import json
import os
import re
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from .capture import recordings_dir
from .transcribe import TRANSCRIPT_JSON, TRANSCRIPT_TXT, _format_transcript, _merge

# --- reconciliation parameters ------------------------------------------------
DEFAULT_PROVIDER = "claude-code"
RECONCILIATION_JSON = "reconciliation.json"
TIMEOUT = 300                       # seconds to wait for the provider (as summarize)

THEM_RE = re.compile(r"^Them \d+$")
# Statistics also cover the plain "Them" a single-survivor collapse produces.
ANY_THEM_RE = re.compile(r"^Them(?: \d+)?$")
# One wrapping Markdown fence is tolerated (a deterministic unwrap, not a re-ask).
FENCE_RE = re.compile(r"^```(?:json)?[ \t]*\r?\n(?P<body>.*)\r?\n```$", re.DOTALL)

DEFAULT_PROMPT = (
    "You are reconciling speaker labels in a diarized meeting transcript. Lines are "
    'timestamped [hh:mm:ss] and labeled: "You" is the person who recorded the '
    'meeting; remote speakers appear as "Them 1", "Them 2", ... -- labels produced '
    "by acoustic diarization, which on compressed meeting audio often over-splits: "
    "one real person may appear under several labels.\n\n"
    "The input starts with a LABEL STATISTICS block (per-label speaking time and "
    "segment count) and may include a SPEAKER COUNT HINT (an upper bound on the real "
    "number of remote speakers), followed by the transcript.\n\n"
    "Decide which labels are the same real person, from conversational evidence "
    "only: question -> answer adjacency (the answerer is not the asker), "
    "first-person continuity (one 'I' finishing a thought across labels), topic or "
    "role ownership, and names used by other participants. Be conservative: merge "
    "two labels only on clear evidence; when in doubt keep them separate. You can "
    "only merge labels, never split them.\n\n"
    "Output STRICT JSON only -- no prose, no code fences -- exactly this shape:\n"
    '{"merges": {"<label to remove>": "<label it belongs to>", ...}, '
    '"rationale": "<brief justification>"}\n'
    'Rules: every key and value must be an existing "Them N" label from this '
    'transcript; never use "You"; no self-merges; an empty "merges" object is a '
    "valid answer meaning all labels are distinct people."
)


class ReconcileError(RuntimeError):
    """Reconciliation cannot proceed (e.g. not diarized, or the provider fails)."""


# --- the provider seam --------------------------------------------------------


class Reconciler(Protocol):
    """A pluggable label-reconciliation backend.

    Implement ``reconcile`` and register the class in ``PROVIDERS`` to add a new
    backend -- nothing else in this module changes. Implementations return the
    provider's *raw* response text: parsing and validation happen in this
    module, so the merge-mapping-only guard is provider-agnostic.
    """

    def reconcile(self, payload: str, *, prompt: str, model: str | None) -> str:
        """Return the provider's raw response to ``payload`` (expected: strict JSON)."""
        ...


class ClaudeCodeReconciler:
    """Reconcile via the Claude Code CLI (``claude -p``), reading from stdin.

    Uses your existing Claude Code install + login -- no API key, no dependency.
    The composed document is piped via stdin so the instruction stays in ``-p``
    and a long transcript never approaches an argv size limit.
    """

    def reconcile(self, payload: str, *, prompt: str, model: str | None) -> str:
        cmd = ["claude", "-p", prompt]
        if model:
            cmd += ["--model", model]
        try:
            proc = subprocess.run(
                cmd, input=payload, capture_output=True, text=True, timeout=TIMEOUT
            )
        except FileNotFoundError as e:
            raise ReconcileError(
                "claude CLI not found - install Claude Code, or pick another backend "
                "via --provider / SCRIBE_RECONCILE_PROVIDER."
            ) from e
        except subprocess.TimeoutExpired as e:
            raise ReconcileError(
                f"claude timed out after {TIMEOUT}s reconciling speaker labels."
            ) from e
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise ReconcileError(f"claude exited {proc.returncode}: {detail}")
        body = proc.stdout.strip()
        if not body:
            raise ReconcileError("claude returned an empty response.")
        return body


# Provider registry. Add a backend by implementing ``Reconciler`` and adding it
# here, e.g. "anthropic": AnthropicReconciler or "ollama": OllamaReconciler.
PROVIDERS: dict[str, Callable[[], Reconciler]] = {
    "claude-code": ClaudeCodeReconciler,
}


def _get_provider(name: str) -> Reconciler:
    """Instantiate the named provider, or raise listing the available ones."""
    factory = PROVIDERS.get(name)
    if factory is None:
        avail = ", ".join(sorted(PROVIDERS))
        raise ReconcileError(f"Unknown reconcile provider {name!r}. Available: {avail}.")
    return factory()


# --- knob resolution ----------------------------------------------------------


def _env(name: str) -> str:
    """An env var's value, where empty or whitespace-only counts as unset."""
    return os.environ.get(name, "").strip()


def _resolve_provider(cli: str | None) -> str:
    """Provider precedence: CLI flag > ``SCRIBE_RECONCILE_PROVIDER`` env > default."""
    return cli or _env("SCRIBE_RECONCILE_PROVIDER") or DEFAULT_PROVIDER


def _resolve_model(cli: str | None) -> str | None:
    """Model precedence: CLI flag > ``SCRIBE_RECONCILE_MODEL`` env > None (provider default)."""
    return cli or _env("SCRIBE_RECONCILE_MODEL") or None


def _resolve_prompt(cli: str | None) -> str:
    """Prompt precedence: CLI flag (literal text) > ``SCRIBE_RECONCILE_PROMPT`` (file) > default."""
    if cli:
        return cli
    path = _env("SCRIBE_RECONCILE_PROMPT")
    if path:
        try:
            return Path(path).expanduser().read_text(encoding="utf-8")
        except OSError as e:
            raise ReconcileError(
                f"Could not read SCRIBE_RECONCILE_PROMPT file {path!r}: {e}"
            ) from e
    return DEFAULT_PROMPT


def _resolve_speakers_hint(cli: object) -> int | None:
    """Headcount hint: None stays None; an explicit hint must be a positive int.

    Typed loosely on purpose -- the value arrives straight from argparse/callers,
    so a non-integer becomes a clean ReconcileError instead of a TypeError.
    """
    if cli is None:
        return None
    # bool subclasses int: True must not slip through as a headcount of 1.
    if not isinstance(cli, int) or isinstance(cli, bool) or cli < 1:
        raise ReconcileError("--speakers must be a positive integer.")
    return cli


def _latest_meeting() -> Path:
    """Most recent meeting dir under ``recordings_dir()`` (timestamps sort lexically)."""
    base = recordings_dir()
    dirs = [p for p in base.iterdir() if p.is_dir()] if base.is_dir() else []
    if not dirs:
        raise ReconcileError(
            f"No recordings found in {base} - run `scribe capture` first?"
        )
    return max(dirs, key=lambda p: p.name)


# --- label bookkeeping (pure functions over plain segment dicts) --------------


def _label_number(label: str) -> int:
    """The N in ``"Them N"``, 0 for the plain ``"Them"`` (renumbering tiebreak / ordering)."""
    parts = label.split()
    return int(parts[1]) if len(parts) > 1 else 0


def _remote_labels(segments: list[dict]) -> set[str]:
    """The distinct *numbered* remote labels (``"Them N"``) currently in use.

    Deliberately strict: this set drives the merge mapping's membership rule and
    the "fewer than two labels, nothing to reconcile" early exit, both of which
    are about labels diarize actually split. Statistics use the wider
    ``ANY_THEM_RE`` so a collapsed plain ``"Them"`` still gets reported.
    """
    return {s["label"] for s in segments if THEM_RE.match(str(s["label"]))}


def _label_stats(segments: list[dict]) -> dict[str, dict]:
    """Per remote label (``"Them N"`` *or* a collapsed plain ``"Them"``): seconds + count."""
    stats: dict[str, dict] = {}
    for seg in segments:
        label = str(seg["label"])
        if not ANY_THEM_RE.match(label):
            continue
        entry = stats.setdefault(label, {"seconds": 0.0, "segments": 0})
        entry["seconds"] += float(seg["end"]) - float(seg["start"])
        entry["segments"] += 1
    return {
        label: {"seconds": round(entry["seconds"], 3), "segments": entry["segments"]}
        for label, entry in sorted(stats.items(), key=lambda kv: _label_number(kv[0]))
    }


def _compose_payload(
    segments: list[dict], stats: dict[str, dict], hint: int | None
) -> str:
    """The per-run document sent to the provider (stats + optional hint + transcript)."""
    lines = ["LABEL STATISTICS (remote speakers):"]
    for label, entry in stats.items():
        lines.append(
            f"- {label}: {entry['seconds']:.1f} s speaking time, "
            f"{entry['segments']} segments"
        )
    if hint is not None:
        lines.append(f"SPEAKER COUNT HINT: at most {hint} real remote speakers.")
    lines += ["", "TRANSCRIPT:", _format_transcript(segments).rstrip("\n")]
    return "\n".join(lines) + "\n"


def _parse_response(text: str) -> tuple[dict[str, str], str]:
    """Parse the provider's reply into ``(merges, rationale)``; strict, one fence tolerated."""
    body = text.strip()
    fenced = FENCE_RE.match(body)
    if fenced:
        body = fenced.group("body").strip()

    def bad(reason: str) -> ReconcileError:
        return ReconcileError(
            f"Could not read a merge mapping from the provider's response ({reason}). "
            f"Re-run `scribe reconcile`. Response starts: {text[:200]!r}"
        )

    try:
        data = json.loads(body)
    except json.JSONDecodeError as e:
        raise bad(f"not valid JSON: {e}") from e
    if not isinstance(data, dict):
        raise bad("top level is not a JSON object")
    if "merges" not in data:
        raise bad('no "merges" key')
    merges = data["merges"]
    if not isinstance(merges, dict):
        raise bad('"merges" is not a JSON object')
    for key, value in merges.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise bad('"merges" must map label strings to label strings')
    rationale = data.get("rationale", "")
    if not isinstance(rationale, str):
        raise bad('"rationale" is not a string')
    return dict(merges), rationale


def _resolve_merges(merges: dict[str, str], labels: set[str]) -> dict[str, str]:
    """Validate the raw mapping and resolve chains to final targets.

    Every key and value must be one of ``labels`` (which also rejects ``"You"``
    and invented labels); self-merges and cycles are errors. The result maps
    each merged-away label to its final surviving label.
    """
    for key, value in merges.items():
        for label in (key, value):
            if label not in labels:
                raise ReconcileError(
                    f"Provider returned unknown label {label!r}; "
                    f"current labels: {', '.join(sorted(labels, key=_label_number))}."
                )
        if key == value:
            raise ReconcileError(f"Provider returned a self-merge: {key!r} -> {value!r}.")

    resolved: dict[str, str] = {}
    for key in merges:
        seen = {key}
        target = merges[key]
        while target in merges:
            if target in seen:
                raise ReconcileError(
                    f"Provider returned a merge cycle through {target!r}; "
                    "re-run `scribe reconcile`."
                )
            seen.add(target)
            target = merges[target]
        resolved[key] = target
    return resolved


def _renumber(segments: list[dict]) -> tuple[list[dict], dict[str, str]]:
    """Renumber surviving remote labels by speaking time; return (segments, rename map).

    Mirrors diarize's rule: most talkative = ``"Them 1"``, ties broken by the
    surviving label's previous number (lower first); a single surviving remote
    label collapses to plain ``"Them"``.
    """
    seconds: dict[str, float] = {}
    for seg in segments:
        label = str(seg["label"])
        if THEM_RE.match(label):
            seconds[label] = seconds.get(label, 0.0) + (
                float(seg["end"]) - float(seg["start"])
            )
    if len(seconds) <= 1:
        rename = {label: "Them" for label in seconds}
    else:
        ranked = sorted(seconds, key=lambda label: (-seconds[label], _label_number(label)))
        rename = {label: f"Them {i}" for i, label in enumerate(ranked, start=1)}
    out = [dict(seg, label=rename.get(str(seg["label"]), seg["label"])) for seg in segments]
    return out, rename


def _artifact_mode(path: Path) -> int:
    """The mode a rewritten ``path`` should keep: its own, else the umask default.

    ``mkstemp`` creates at 0600 and ``os.replace`` carries that mode onto the
    final path, so without this an existing 0644 ``transcript.txt`` would be
    silently tightened to 0600 (and flip back on the next `scribe diarize`).
    """
    try:
        return stat.S_IMODE(path.stat().st_mode)
    except OSError:
        umask = os.umask(0)  # read-only use: restored immediately
        os.umask(umask)
        return 0o666 & ~umask


def _write_atomic(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` atomically (temp file alongside + ``os.replace``).

    The diarize model-cache atomicity pattern applied to text artifacts: no
    torn file ever sits at a final path, so an interrupted run is recovered by
    simply re-running the stage. The target's permissions are preserved (see
    ``_artifact_mode``) -- unlike diarize, this rewrites files that already exist.
    """
    mode = _artifact_mode(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except OSError as e:
        raise ReconcileError(f"Could not write {path}: {e}") from e
    finally:
        Path(tmp).unlink(missing_ok=True)


def _dumps(payload: dict) -> str:
    """The repo's JSON artifact rendering."""
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _read_transcript(mdir: Path) -> dict:
    """The meeting's ``transcript.json``, required to carry diarized labels."""
    path = mdir / TRANSCRIPT_JSON
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ReconcileError(
            f"No {TRANSCRIPT_JSON} in {mdir} - run `scribe transcribe` and "
            "`scribe diarize` first."
        ) from None
    except (json.JSONDecodeError, TypeError) as e:
        raise ReconcileError(f"Could not read {path}: {e}") from e
    if not isinstance(data, dict) or "segments" not in data:
        raise ReconcileError(f"Could not read segments from {path}.")
    if "diarized" not in data:
        raise ReconcileError(
            f"{TRANSCRIPT_JSON} in {mdir} has no diarized labels - "
            "run `scribe diarize` first."
        )
    segments = data["segments"]
    if not isinstance(segments, list):
        raise ReconcileError(f"Could not read segments from {path}.")
    # Every later step indexes these fields; a hand-edited or truncated file
    # must surface as a ReconcileError, never as a traceback from deep inside.
    for i, seg in enumerate(segments):
        try:
            float(seg["start"])
            float(seg["end"])
            str(seg["label"])
            str(seg["text"])
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise ReconcileError(f"Malformed segment {i} in {path}: {e}") from e
    return data


def _compose_marker_map(
    prior: object, this_run: dict[str, str], labels: set[str]
) -> dict[str, str]:
    """This run's map, composed with a pre-existing ``reconciled`` marker's.

    Keeps the marker traceable to the labels *diarize* originally emitted across
    re-runs. A missing, foreign or hand-edited prior marker is ignored (this
    run's map stands on its own) -- including a *partial* one: composing through
    a prior map that does not cover every label this run saw would silently drop
    the uncovered ones from the marker.
    """
    if not isinstance(prior, dict):
        return this_run
    prior_map = prior.get("label_map")
    if not isinstance(prior_map, dict) or not prior_map:
        return this_run
    if not all(
        isinstance(k, str) and isinstance(v, str) and v in labels
        for k, v in prior_map.items()
    ):
        return this_run
    if set(prior_map.values()) != labels:
        return this_run
    return {orig: this_run[prev] for orig, prev in prior_map.items()}


# --- orchestration ------------------------------------------------------------


def reconcile(
    meeting_dir: str | os.PathLike[str] | None = None,
    *,
    speakers: int | None = None,
    provider: str | None = None,
    model: str | None = None,
    prompt: str | None = None,
) -> Path:
    """Merge over-split ``Them N`` labels via an LLM; return the transcript path.

    ``meeting_dir`` defaults to the most recent recording and must already be
    diarized. The resolved provider sees the labeled transcript plus per-label
    statistics (and ``speakers`` as an upper-bound hint) and answers with a
    merge mapping only; the mapping is validated, applied mechanically, and the
    survivors are renumbered by speaking time. Rewrites ``transcript.txt`` /
    ``transcript.json`` and writes ``reconciliation.json``.
    """
    mdir = Path(meeting_dir).expanduser() if meeting_dir else _latest_meeting()
    if not mdir.is_dir():
        raise ReconcileError(f"Meeting dir not found: {mdir}")

    data = _read_transcript(mdir)
    segments: list[dict] = data["segments"]

    # Resolved before the early exit below, so bad flags always fail the same way.
    provider_name = _resolve_provider(provider)
    model_name = _resolve_model(model)
    prompt_text = _resolve_prompt(prompt)
    hint = _resolve_speakers_hint(speakers)
    reconciler = _get_provider(provider_name)

    out = mdir / TRANSCRIPT_TXT
    labels = _remote_labels(segments)
    if len(labels) < 2:
        print(
            f"Only {len(labels)} distinct 'Them N' label(s) in {TRANSCRIPT_JSON} - "
            "nothing to reconcile.",
            file=sys.stderr,
        )
        return out

    stats_before = _label_stats(segments)
    payload = _compose_payload(segments, stats_before, hint)
    provider_label = provider_name + (f"/{model_name}" if model_name else "")
    print(f"Reconciling {len(labels)} remote labels via {provider_label}...", file=sys.stderr)

    raw_text = reconciler.reconcile(payload, prompt=prompt_text, model=model_name)
    merges, rationale = _parse_response(raw_text)
    resolved = _resolve_merges(merges, labels)

    applied = [
        dict(seg, label=resolved.get(str(seg["label"]), seg["label"]))
        for seg in segments
    ]
    relabeled, rename = _renumber(applied)
    this_run_map = {
        lb: rename[resolved.get(lb, lb)] for lb in sorted(labels, key=_label_number)
    }

    groups: dict[str, list[dict]] = {}
    for seg in relabeled:
        groups.setdefault(str(seg["label"]), []).append(
            {"start": seg["start"], "end": seg["end"], "text": seg["text"]}
        )
    merged = _merge(list(groups.items()))

    # Artifacts, atomically, in a fixed order: transcript.json's `reconciled`
    # marker lands last as the commit record for the whole run.
    _write_atomic(
        mdir / RECONCILIATION_JSON,
        _dumps(
            {
                "params": {
                    "provider": provider_name,
                    "model": model_name,
                    "speakers_hint": hint,
                },
                "stats_before": stats_before,
                "stats_after": _label_stats(merged),
                "merges": merges,
                "label_map": this_run_map,
                "rationale": rationale,
            }
        ),
    )
    _write_atomic(out, _format_transcript(merged))
    data["segments"] = merged
    data["reconciled"] = {
        "provider": provider_name,
        "model": model_name,
        "speakers_hint": hint,
        "label_map": _compose_marker_map(data.get("reconciled"), this_run_map, labels),
    }
    _write_atomic(mdir / TRANSCRIPT_JSON, _dumps(data))

    survivors = len(set(this_run_map.values()))
    if resolved:
        print(
            f"  -> merged {len(resolved)} label(s); {survivors} remote speaker(s) remain",
            file=sys.stderr,
        )
    else:
        print("  -> no merges suggested; labels unchanged", file=sys.stderr)
    print(f"\nTranscript -> {out}", file=sys.stderr)
    return out
