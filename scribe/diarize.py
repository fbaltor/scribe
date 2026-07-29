"""Speaker diarization for meetings.

Splits the remote track's single "Them" label into "Them 1", "Them 2", ...
using sherpa-onnx offline diarization (pyannote segmentation-3.0 ONNX +
3D-Speaker CAM++ embeddings). CPU-only, no torch, no HuggingFace gating: both
models (~35 MB) download once from ungated GitHub releases into ``models_dir()``.

A separate stage (rather than a ``transcribe`` flag) so re-runs are cheap:
tuning ``--threshold`` / ``--speakers`` only re-diarizes ``remote.wav``, never
re-transcribes. Every run re-derives the transcript from the per-track
``mic.json`` / ``remote.json``, so it is idempotent and a stale (or garbage)
``transcript.txt`` has no influence. The merged transcript format has one
source of truth: ``_merge`` / ``_format_transcript`` are imported from
``scribe.transcribe``, which keeps a single-remote-speaker diarize run
byte-identical to transcribe's own output.

Writes into the meeting dir:

  transcript.txt    merged, relabeled ("You" / "Them N") -- fully rewritten
  transcript.json   structured mirror + top-level "diarized" params marker
  diarization.json  params, raw engine turns, post-filter turns, label map
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from .capture import recordings_dir
from .transcribe import (
    TRANSCRIPT_JSON,
    TRANSCRIPT_TXT,
    _format_transcript,
    _merge,
    models_dir,
)

# --- diarization parameters --------------------------------------------------
DEFAULT_THRESHOLD = 0.65    # clustering threshold; larger => fewer speakers
MIN_CLUSTER_SECONDS = 15.0  # auto-mode post-filter: fold clusters with less total speech
NUM_THREADS = 4
MIN_DURATION_ON = 0.3
MIN_DURATION_OFF = 0.5

MIC_JSON, REMOTE_JSON, REMOTE_WAV = "mic.json", "remote.json", "remote.wav"
DIARIZATION_JSON = "diarization.json"

# Module-level URL constants on purpose: tests point them at file:// fixtures
# (urlretrieve handles the file scheme), making the download/extraction paths
# testable offline -- the model-acquisition seam, like _diarize_wav is the
# engine seam.
SEGMENTATION_DIR = "sherpa-onnx-pyannote-segmentation-3-0"
SEGMENTATION_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
)
EMBEDDING_FILENAME = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
EMBEDDING_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/"  # (sic) upstream release tag is misspelled
    + EMBEDDING_FILENAME
)


class DiarizeError(RuntimeError):
    """Diarization cannot proceed (e.g. missing inputs, models, or the engine fails)."""


def _resolve_threshold(cli: float | None) -> float:
    """Threshold precedence: CLI flag > ``SCRIBE_DIARIZE_THRESHOLD`` env > default.

    An empty or whitespace-only env var counts as unset, matching the other
    stages' resolver semantics.
    """
    if cli is not None:
        return cli
    raw = os.environ.get("SCRIBE_DIARIZE_THRESHOLD", "").strip()
    if not raw:
        return DEFAULT_THRESHOLD
    try:
        return float(raw)
    except ValueError as e:
        raise DiarizeError(f"SCRIBE_DIARIZE_THRESHOLD must be a number, got {raw!r}.") from e


def _resolve_speakers(cli: int | None) -> int:
    """Speaker count: None -> -1 (sherpa's auto-detect); an explicit count must be >= 1."""
    if cli is None:
        return -1
    if cli < 1:
        raise DiarizeError("--speakers must be a positive integer.")
    return cli


def _latest_meeting() -> Path:
    """Most recent meeting dir under ``recordings_dir()`` (timestamps sort lexically)."""
    base = recordings_dir()
    dirs = [p for p in base.iterdir() if p.is_dir()] if base.is_dir() else []
    if not dirs:
        raise DiarizeError(
            f"No recordings found in {base} - run `scribe capture` first?"
        )
    return max(dirs, key=lambda p: p.name)


def _read_segments(path: Path) -> list[dict]:
    """Segments from one per-track JSON (``{"language", "segments"}``)."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))["segments"]
    except FileNotFoundError:
        raise DiarizeError(
            f"No {path.name} in {path.parent} - run `scribe transcribe` first."
        ) from None
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        raise DiarizeError(f"Could not read segments from {path}: {e}") from e


# --- turn geometry / labeling (pure functions over plain dicts) ---------------


def _overlap(a: dict, b: dict) -> float:
    """Seconds the two ``{"start", "end"}`` intervals share (0.0 when disjoint)."""
    return max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))


def _gap(a: dict, b: dict) -> float:
    """Seconds between the two intervals (0.0 when they touch or overlap)."""
    return max(0.0, max(a["start"], b["start"]) - min(a["end"], b["end"]))


def _speech_seconds(turns: list[dict]) -> dict[int, float]:
    """Total speech seconds per cluster id."""
    seconds: dict[int, float] = {}
    for t in turns:
        seconds[t["speaker"]] = seconds.get(t["speaker"], 0.0) + (t["end"] - t["start"])
    return seconds


def _best_cluster(
    interval: dict, cluster_turns: dict[int, list[dict]], seconds: dict[int, float]
) -> int:
    """The cluster that best explains ``interval``.

    Scored by (total overlap desc, temporal gap asc, cluster speech desc,
    cluster id asc) -- deterministic and order-independent, so overlapping
    intervals go to the speaker they share the most time with, and intervals
    overlapping nothing fall back to the temporally nearest speaker.
    """

    def score(c: int) -> tuple[float, float, float, int]:
        total = sum(_overlap(interval, t) for t in cluster_turns[c])
        nearest = min(_gap(interval, t) for t in cluster_turns[c])
        return (total, -nearest, seconds[c], -c)

    return max(cluster_turns, key=score)


def _fold_small_clusters(
    turns: list[dict], min_seconds: float = MIN_CLUSTER_SECONDS
) -> list[dict]:
    """Auto-mode post-filter: speakers below ``min_seconds`` of speech lose their identity.

    Their turns are dropped from the surviving turn set, so their transcribed
    segments are absorbed by the nearest surviving speaker in
    ``_label_segments`` (nothing is ever deleted from the transcript). If no
    cluster reaches the minimum (a very short meeting), the single largest one
    survives (ties -> smaller id). Forced ``--speakers N`` bypasses this filter.
    """
    if not turns:
        return []
    seconds = _speech_seconds(turns)
    kept = {c for c, s in seconds.items() if s >= min_seconds}
    if not kept:
        kept = {max(seconds, key=lambda c: (seconds[c], -c))}
    return [dict(t) for t in turns if t["speaker"] in kept]


def _label_segments(
    segments: list[dict], turns: list[dict]
) -> tuple[list[tuple[dict, str]], dict[int, str | None]]:
    """Assign a speaker label to every remote segment.

    Returns ``(labeled, label_map)``: ``labeled`` pairs each input segment (in
    input order, content untouched) with its label; ``label_map`` maps cluster
    id -> ``"Them N"`` / ``"Them"`` / ``None`` (owns no segment). Labels are
    numbered by total assigned speaking time (most talkative = "Them 1"; ties
    -> smaller cluster id). When at most one cluster ends up owning segments,
    the label stays plain "Them" -- a lone "Them 1" would be noise.
    """
    cluster_turns: dict[int, list[dict]] = {}
    for t in turns:
        cluster_turns.setdefault(t["speaker"], []).append(t)

    if not segments:
        return [], {c: None for c in cluster_turns}
    if len(cluster_turns) <= 1:
        return [(s, "Them") for s in segments], {c: "Them" for c in cluster_turns}

    seconds = _speech_seconds(turns)
    assigned = [_best_cluster(s, cluster_turns, seconds) for s in segments]
    owned: dict[int, float] = {}
    for seg, c in zip(segments, assigned):
        owned[c] = owned.get(c, 0.0) + (seg["end"] - seg["start"])

    label_map: dict[int, str | None] = {c: None for c in cluster_turns}
    if len(owned) <= 1:
        for c in owned:
            label_map[c] = "Them"
        return [(s, "Them") for s in segments], label_map

    ranked = sorted(owned, key=lambda c: (-owned[c], c))
    names = {c: f"Them {i}" for i, c in enumerate(ranked, start=1)}
    label_map.update(names)
    return [(s, names[c]) for s, c in zip(segments, assigned)], label_map


# --- model acquisition ---------------------------------------------------------


def _download(url: str, target: Path, cache: Path) -> None:
    """Fetch ``url`` to ``target`` atomically (temp file in ``cache`` + ``os.replace``).

    No partial file ever sits at the final path: an interrupted or failed
    fetch leaves nothing behind, so a later run fetches again cleanly.
    """
    fd, tmp = tempfile.mkstemp(dir=cache, suffix=".part")
    os.close(fd)
    try:
        urllib.request.urlretrieve(url, tmp)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp, target)
    except OSError as e:
        raise DiarizeError(f"Could not download {url}: {e}") from e
    finally:
        Path(tmp).unlink(missing_ok=True)


def _extract_segmentation(tarball: Path, target: Path, cache: Path) -> None:
    """Stream the ``model.onnx`` member out of the ``.tar.bz2`` atomically.

    ``extractfile`` on the one wanted member (never ``extractall``) sidesteps
    the py3.9 extraction-filter gap and any path-traversal surface; the bytes
    go to a temp file in ``cache`` first, then ``os.replace`` into place.
    """
    fd, tmp = tempfile.mkstemp(dir=cache, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as dst, tarfile.open(tarball, "r:bz2") as tf:
            member = next(
                (m for m in tf.getmembers() if m.name.endswith("/model.onnx")), None
            )
            if member is None:
                raise DiarizeError(f"No model.onnx member found in {SEGMENTATION_URL}")
            src = tf.extractfile(member)
            if src is None:
                raise DiarizeError(f"Unreadable model.onnx member in {SEGMENTATION_URL}")
            shutil.copyfileobj(src, dst)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp, target)
    except (OSError, tarfile.TarError) as e:
        raise DiarizeError(f"Could not extract {SEGMENTATION_URL}: {e}") from e
    finally:
        Path(tmp).unlink(missing_ok=True)


def _ensure_models() -> tuple[Path, Path]:
    """Both model files, downloaded on first use; returns (segmentation, embedding).

    Files already present short-circuit (no network access). Both artifacts
    land atomically, so a failed run never poisons the cache.
    """
    cache = models_dir()
    cache.mkdir(parents=True, exist_ok=True)

    seg = cache / SEGMENTATION_DIR / "model.onnx"
    if not seg.exists():
        print("Downloading pyannote segmentation model (6 MB)...", file=sys.stderr)
        fd, tarball = tempfile.mkstemp(dir=cache, suffix=".tar.bz2.part")
        os.close(fd)
        try:
            try:
                urllib.request.urlretrieve(SEGMENTATION_URL, tarball)
            except OSError as e:
                raise DiarizeError(f"Could not download {SEGMENTATION_URL}: {e}") from e
            _extract_segmentation(Path(tarball), seg, cache)
        finally:
            Path(tarball).unlink(missing_ok=True)

    emb = cache / EMBEDDING_FILENAME
    if not emb.exists():
        print("Downloading 3D-Speaker CAM++ embedding model (28 MB)...", file=sys.stderr)
        _download(EMBEDDING_URL, emb, cache)

    return seg, emb


# --- the engine seam -------------------------------------------------------------


def _progress(processed: int, total: int) -> int:
    """sherpa-onnx progress callback: one updating stderr line; must return 0."""
    pct = 100.0 * processed / total if total else 100.0
    print(f"\r  diarizing... {pct:.0f}%", end="", file=sys.stderr, flush=True)
    return 0


def _diarize_wav(wav: Path, *, num_clusters: int, threshold: float) -> list[dict]:
    """Run sherpa-onnx offline diarization on ``wav``; the module's engine seam.

    Returns speech turns as ``{"start", "end", "speaker"}`` dicts ordered by
    start time. This is the only place that touches sherpa-onnx/soundfile --
    they are imported lazily here so the default test suite (which patches
    this function) runs without them, mirroring transcribe's ``_load_model``.
    """
    try:
        import sherpa_onnx
        import soundfile as sf
    except ImportError as e:
        raise DiarizeError(
            "sherpa-onnx/soundfile is not installed - run `mise run dev` "
            "(installs them into the project .venv via uv)."
        ) from e

    seg_model, emb_model = _ensure_models()
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(seg_model)
            ),
            num_threads=NUM_THREADS,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(emb_model), num_threads=NUM_THREADS
        ),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=num_clusters, threshold=threshold
        ),
        min_duration_on=MIN_DURATION_ON,
        min_duration_off=MIN_DURATION_OFF,
    )
    if not config.validate():
        raise DiarizeError(
            "Invalid diarization config - the model files may be corrupt; "
            f"delete {seg_model} and {emb_model} and re-run to re-download."
        )
    try:
        sd = sherpa_onnx.OfflineSpeakerDiarization(config)
        audio, sr = sf.read(str(wav), dtype="float32", always_2d=True)
        if sr != sd.sample_rate:
            raise DiarizeError(f"{wav} is {sr} Hz; the diarizer expects {sd.sample_rate} Hz.")
        result = sd.process(audio[:, 0], callback=_progress)
        print(file=sys.stderr)  # newline after the \r progress line
        turns = [
            {"start": float(r.start), "end": float(r.end), "speaker": int(r.speaker)}
            for r in result.sort_by_start_time()
        ]
    except DiarizeError:
        raise
    except Exception as e:  # noqa: BLE001 - surface any engine failure as DiarizeError
        raise DiarizeError(f"Diarization failed: {e}") from e
    return turns


# --- orchestration ----------------------------------------------------------------


def diarize(
    meeting_dir: str | os.PathLike[str] | None = None,
    *,
    speakers: int | None = None,
    threshold: float | None = None,
) -> Path:
    """Diarize a meeting's remote track and rewrite the labeled transcript.

    ``meeting_dir`` defaults to the most recent recording; it must already be
    transcribed (``mic.json`` + ``remote.json``). ``speakers`` forces a known
    remote-speaker count (None = auto-detect); ``threshold`` tunes auto-mode
    clustering (larger = fewer speakers). Rewrites ``transcript.txt`` /
    ``transcript.json``, writes ``diarization.json``, and returns the
    transcript path. Everything is re-derived from the per-track JSONs plus a
    fresh diarization -- never from a previous transcript -- and ``mic.json``
    / ``remote.json`` are never modified.
    """
    mdir = Path(meeting_dir).expanduser() if meeting_dir else _latest_meeting()
    if not mdir.is_dir():
        raise DiarizeError(f"Meeting dir not found: {mdir}")
    wav = mdir / REMOTE_WAV
    if not wav.exists():
        raise DiarizeError(
            f"Missing {REMOTE_WAV} in {mdir} - is this a captured meeting dir?"
        )

    mic_segs = _read_segments(mdir / MIC_JSON)
    remote_segs = _read_segments(mdir / REMOTE_JSON)
    n = _resolve_speakers(speakers)
    thr = _resolve_threshold(threshold)

    print(
        f"Diarizing {REMOTE_WAV} (speakers={'auto' if n < 0 else n}, threshold={thr})...",
        file=sys.stderr,
    )
    raw = _diarize_wav(wav, num_clusters=n, threshold=thr)
    # The min-speech fold only applies in auto mode: a forced count is the
    # user's assertion of the headcount, so no cluster is folded away.
    turns = _fold_small_clusters(raw) if n < 0 else [dict(t) for t in raw]
    labeled, label_map = _label_segments(remote_segs, turns)
    for c in {t["speaker"] for t in raw}:
        label_map.setdefault(c, None)  # folded clusters: recorded, unlabeled

    groups: dict[str, list[dict]] = {}
    for seg, label in labeled:
        groups.setdefault(label, []).append(
            {"start": seg["start"], "end": seg["end"], "text": seg["text"]}
        )
    merged = _merge([("You", mic_segs), *groups.items()])

    params = {
        "num_clusters": n,
        "threshold": thr,
        "min_cluster_seconds": MIN_CLUSTER_SECONDS,
        "segmentation_model": SEGMENTATION_DIR,
        "embedding_model": EMBEDDING_FILENAME,
    }
    out = mdir / TRANSCRIPT_TXT
    out.write_text(_format_transcript(merged), encoding="utf-8")
    (mdir / TRANSCRIPT_JSON).write_text(
        json.dumps({"segments": merged, "diarized": params}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (mdir / DIARIZATION_JSON).write_text(
        json.dumps(
            {
                "params": params,
                "raw_turns": raw,
                "turns": turns,
                "labels": {str(c): label for c, label in sorted(label_map.items())},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    labels_used = sorted(
        {label for label in label_map.values() if label}, key=lambda s: (len(s), s)
    )
    print(
        f"  -> {len(raw)} turns, remote labeled: {', '.join(labels_used) or 'Them'}",
        file=sys.stderr,
    )
    print(f"\nTranscript -> {out}", file=sys.stderr)
    return out
