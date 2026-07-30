"""Transcription for meetings and single audio files.

Produces a chronological, speaker-labeled transcript using faster-whisper
(CTranslate2). Two input modes, one output contract:

- Meeting dir (from `scribe capture`): the two tracks already separate the
  speakers, so each is transcribed on its own (``mic.wav`` -> "You",
  ``remote.wav`` -> "Them") and the segments are merged by start time -- no
  diarization engine needed. Outputs land in the dir itself.
- Single audio file (e.g. a WhatsApp voice note; any format faster-whisper/PyAV
  decodes): transcribed alone, every segment labeled "Speaker". Outputs land in
  a sibling dir named after the file's stem (``x/note.ogg`` -> ``x/note/``).
  That dir is refused if it is itself a capture dir, and is removed again if
  the run fails before writing anything into it.

Writes (into the meeting dir / the stem dir):

  <stem>.json     per-source segments + detected language (re-mergeable);
                  mic.json / remote.json in meeting mode
  transcript.txt  merged, labeled, timestamped (consumed by `summarize`)
  transcript.json structured mirror of transcript.txt

The model is multilingual by default (``small``); the language is auto-detected
per source, so a mixed-language call is handled correctly. CPU-only, int8.
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
from pathlib import Path

from .capture import recordings_dir

# --- transcription parameters ----------------------------------------------
DEFAULT_MODEL = "small"   # multilingual; language auto-detected. small.en = English-only.
DEVICE = "cpu"
COMPUTE_TYPE = "int8"     # CPU fast path
VAD_FILTER = True         # Silero VAD: skip silence, fewer hallucinations
BEAM_SIZE = 5

# meeting-dir filename -> speaker label, in transcription order
TRACKS = {"mic.wav": "You", "remote.wav": "Them"}
# label for every segment in single-audio-file mode
SINGLE_TRACK_LABEL = "Speaker"

TRANSCRIPT_TXT = "transcript.txt"
TRANSCRIPT_JSON = "transcript.json"


class TranscribeError(RuntimeError):
    """Transcription cannot proceed (e.g. a track is missing or the model fails)."""


def models_dir() -> Path:
    """Where CT2 weights are cached: env override, else ``<repo>/models``.

    ``SCRIBE_MODELS_DIR`` lets you point at a shared cache; the fallback keeps
    weights inside the repo (gitignored), mirroring ``recordings_dir()``.
    """
    env = os.environ.get("SCRIBE_MODELS_DIR")
    if env:
        return Path(env).expanduser()
    return Path(__file__).resolve().parent.parent / "models"


def _resolve_model(cli: str | None) -> str:
    """Model name precedence: CLI flag > ``SCRIBE_WHISPER_MODEL`` env > default."""
    return cli or os.environ.get("SCRIBE_WHISPER_MODEL") or DEFAULT_MODEL


def _resolve_language(cli: str | None) -> str | None:
    """Language precedence: CLI flag > ``SCRIBE_WHISPER_LANG`` env > None (auto)."""
    return cli or os.environ.get("SCRIBE_WHISPER_LANG") or None


def _latest_meeting() -> Path:
    """Most recent meeting dir under ``recordings_dir()`` (timestamps sort lexically)."""
    base = recordings_dir()
    dirs = [p for p in base.iterdir() if p.is_dir()] if base.is_dir() else []
    if not dirs:
        raise TranscribeError(
            f"No recordings found in {base} - run `scribe capture` first?"
        )
    return max(dirs, key=lambda p: p.name)


def _load_model(model: str):
    """Construct a faster-whisper ``WhisperModel`` (CPU, int8), or raise TranscribeError."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:
        raise TranscribeError(
            "faster-whisper is not installed - run `mise run dev` "
            "(installs it into the project .venv via uv)."
        ) from e
    cache = models_dir()
    cache.mkdir(parents=True, exist_ok=True)
    try:
        return WhisperModel(
            model, device=DEVICE, compute_type=COMPUTE_TYPE, download_root=str(cache)
        )
    except Exception as e:  # noqa: BLE001 - surface any load/download failure as TranscribeError
        raise TranscribeError(f"Could not load model {model!r}: {e}") from e


def _transcribe_track(model, wav: Path, language: str | None) -> tuple[list[dict], str]:
    """Run the model on one WAV; return ``(segments, detected_language)``.

    ``segments`` is a list of ``{start, end, text}`` dicts. This is the only place
    that touches faster-whisper objects -- everything downstream is plain dicts.
    Any engine failure (undecodable / corrupt input) is re-raised as a
    ``TranscribeError`` naming the offending file.
    """
    try:
        segments, info = model.transcribe(
            str(wav), beam_size=BEAM_SIZE, vad_filter=VAD_FILTER, language=language
        )
        segs = [
            {"start": float(s.start), "end": float(s.end), "text": s.text.strip()}
            for s in segments
        ]
        language_detected = info.language
    except Exception as e:  # noqa: BLE001 - any decode/engine failure is a TranscribeError
        raise TranscribeError(f"Could not decode {wav.name}: {e}") from e
    return segs, language_detected


def _merge(tracks: list[tuple[str, list[dict]]]) -> list[dict]:
    """Flatten labeled per-track segments into one list ordered by start time.

    Equal start times are tie-broken by label so the output is deterministic.
    """
    items: list[dict] = []
    for label, segs in tracks:
        for s in segs:
            items.append(
                {"start": s["start"], "end": s["end"], "label": label,
                 "text": s["text"].strip()}
            )
    items.sort(key=lambda x: (x["start"], x["label"]))
    return items


def _fmt_ts(seconds: float) -> str:
    """Seconds -> ``hh:mm:ss``."""
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _format_transcript(merged: list[dict]) -> str:
    """Render merged segments as ``[hh:mm:ss] Label: text`` lines."""
    lines = [f"[{_fmt_ts(seg['start'])}] {seg['label']}: {seg['text']}" for seg in merged]
    return "\n".join(lines) + ("\n" if lines else "")


def _write_json(path: Path, language: str, segments: list[dict]) -> None:
    payload = {"language": language, "segments": segments}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _transcribe_sources(
    out_dir: Path,
    sources: list[tuple[Path, str]],
    *,
    model: str | None,
    language: str | None,
) -> Path:
    """Transcribe labeled ``(audio, label)`` sources into ``out_dir``; return transcript path.

    Shared core of both modes: resolves model/language, writes ``<stem>.json``
    per source, then merges everything into ``transcript.txt`` (+ ``transcript.json``).
    """
    model_name = _resolve_model(model)
    lang = _resolve_language(language)
    print(f"Loading model {model_name!r} (device={DEVICE}, compute={COMPUTE_TYPE})...",
          file=sys.stderr)
    m = _load_model(model_name)

    tracks: list[tuple[str, list[dict]]] = []
    for audio, label in sources:
        print(f"Transcribing {audio.name} ({label})...", file=sys.stderr)
        segs, detected = _transcribe_track(m, audio, lang)
        _write_json(out_dir / f"{audio.stem}.json", detected, segs)
        print(f"  -> {len(segs)} segments, language={detected}", file=sys.stderr)
        tracks.append((label, segs))

    merged = _merge(tracks)
    out = out_dir / TRANSCRIPT_TXT
    out.write_text(_format_transcript(merged), encoding="utf-8")
    (out_dir / TRANSCRIPT_JSON).write_text(
        json.dumps({"segments": merged}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nTranscript -> {out}", file=sys.stderr)
    return out


def transcribe(
    target: str | os.PathLike[str] | None = None,
    *,
    model: str | None = None,
    language: str | None = None,
) -> Path:
    """Transcribe a meeting dir or a single audio file; return the transcript path.

    ``target`` defaults to the most recent recording dir. A dir must hold both
    ``mic.wav`` and ``remote.wav`` (labeled "You"/"Them"); outputs land in the
    dir itself. A file is transcribed alone (every segment labeled "Speaker");
    outputs land in a sibling dir named after the file's stem, created if
    missing. Either way, per-source JSON is written, then the segments are
    merged into ``transcript.txt`` (+ ``transcript.json``).

    Raises ``TranscribeError`` if the input cannot be decoded (naming the file),
    or if the derived stem dir is itself a `scribe capture` dir (holding
    ``mic.wav`` / ``remote.wav``) -- checked before the model is loaded, so a
    captured meeting is never overwritten. A stem dir this run created is
    removed again if the run fails before writing anything; a pre-existing dir
    is always left alone.
    """
    path = Path(target).expanduser() if target else _latest_meeting()
    sources: list[tuple[Path, str]]
    if path.is_file():
        if f"{path.stem}.json" == TRANSCRIPT_JSON:
            raise TranscribeError(
                f"Cannot transcribe {path.name}: its per-file {path.stem}.json "
                f"would collide with the merged {TRANSCRIPT_JSON} artifact - "
                "rename the file first"
            )
        out_dir = path.parent / path.stem
        if any((out_dir / fname).exists() for fname in TRACKS):
            raise TranscribeError(
                f"Cannot transcribe {path.name}: its output dir {out_dir} is a "
                "`scribe capture` dir - transcribe that dir directly, or rename "
                "the file first"
            )
        created = not out_dir.exists()
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise TranscribeError(f"Cannot create output dir {out_dir}: {e}") from e
        sources = [(path, SINGLE_TRACK_LABEL)]
        try:
            return _transcribe_sources(out_dir, sources, model=model, language=language)
        except Exception:
            if created:
                # only clean up what this run made; rmdir refuses a non-empty dir,
                # so anything already written is kept
                with contextlib.suppress(OSError):
                    out_dir.rmdir()
            raise
    elif path.is_dir():
        out_dir = path
        sources = []
        for fname, label in TRACKS.items():
            wav = path / fname
            if not wav.exists():
                raise TranscribeError(
                    f"Missing {fname} in {path} - is this a `scribe capture` dir?"
                )
            sources.append((wav, label))
    else:
        raise TranscribeError(
            f"Not found: {path} - expected a meeting dir or an audio file"
        )
    return _transcribe_sources(out_dir, sources, model=model, language=language)
