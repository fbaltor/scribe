"""Push-to-talk dictation with a live preview (``scribe dictate``).

Hold the trigger key and speak: every ``interval`` seconds the utterance so far
is re-transcribed with a fast model (``tiny``, beam 1) and the *stable* part of
the hypothesis -- words two consecutive passes agree on -- becomes the preview.
Release: the full clip goes through the exact path ``scribe serve`` uses
(``serve._transcribe_bytes``: ``base``, beam 5, VAD), and the preview is
rewritten into that final text with a minimal backspace-and-type diff.

Slice 1 (this file today) is **dry run only**: the trigger is read from evdev
without grabbing, audio comes from ``pw-record``, both passes run for real, but
the rewrite ops are only logged -- as counts, never text (dictation is private).
Typing (dotool) and the keyboard grab arrive in later slices; see
``~/.claude/plans/2026-11-29-scribe-dictate-live-preview.md``.

Input devices are read with the stdlib (``struct`` over ``/dev/input/event*``,
discovered via ``/proc/bus/input/devices``), so this stage adds no dependency;
the engines are lazy-imported inside the two ``_*_engine`` seam functions.
"""
from __future__ import annotations

import hashlib
import io
import os
import re
import select
import struct
import subprocess
import sys
import threading
import time
import wave
from array import array
from pathlib import Path
from typing import Callable

DEFAULT_PREVIEW_MODEL = "tiny"
DEFAULT_FINAL_MODEL = "base"     # same as `scribe serve`, so the final text matches it
DEFAULT_KEY = "RIGHTCTRL"
DEFAULT_LANGUAGE = "en"          # matches voxtype's `language = "en"`; "auto" = detect
DEFAULT_INTERVAL = 0.8           # seconds between preview passes

RATE = 16000
BYTES_PER_SEC = RATE * 2         # s16 mono
PREVIEW_BEAM = 1
PREVIEW_WINDOW_S = 29.0          # whisper's 30 s context, minus slack
MAX_CAPTURE_S = 60.0             # same cap as voxtype's max_duration_secs
MIN_AUDIO_S = 1.0                # no preview before this much audio
GATE_WINDOW_S = 2.0              # silence gate looks at the newest audio only
MIN_SPEECH_RMS = 0.005           # full-scale RMS below this = silence (skip the pass)

# Linux input-event-codes.h
EV_KEY = 1
KEY_CODES = {"RIGHTCTRL": 97, "PAUSE": 119, "SCROLLLOCK": 70, "F13": 183}
_EVENT = struct.Struct("llHHi")  # struct input_event: timeval, type, code, value

PW_RECORD = ["pw-record", "--raw", "--rate", str(RATE), "--channels", "1",
             "--format", "s16", "-"]


class DictateError(RuntimeError):
    """Dictation cannot start (no trigger device, engine missing, bad option)."""


# --- resolvers: flag > env > default; an empty env var counts as unset --------

def _env(name: str) -> str | None:
    return os.environ.get(name) or None


def _resolve_str(cli: str | None, env: str, default: str) -> str:
    return cli or _env(env) or default


def _resolve_interval(cli: float | None) -> float:
    if cli is not None:
        value = cli
    else:
        raw = _env("SCRIBE_DICTATE_INTERVAL")
        try:
            value = float(raw) if raw else DEFAULT_INTERVAL
        except ValueError as e:
            raise DictateError(f"SCRIBE_DICTATE_INTERVAL is not a number: {raw!r}") from e
    if value <= 0:
        raise DictateError(f"interval must be > 0, got {value}")
    return value


def _resolve_key(cli: str | None) -> int:
    name = _resolve_str(cli, "SCRIBE_DICTATE_KEY", DEFAULT_KEY).upper()
    if name not in KEY_CODES:
        raise DictateError(f"unknown key {name!r}; known: {', '.join(sorted(KEY_CODES))}")
    return KEY_CODES[name]


def _resolve_language(cli: str | None) -> str | None:
    lang = _resolve_str(cli, "SCRIBE_DICTATE_LANGUAGE", DEFAULT_LANGUAGE)
    return None if lang.lower() == "auto" else lang


# --- pure text logic ----------------------------------------------------------

def common_prefix_len(a: str, b: str) -> int:
    """Length of the common prefix, in Unicode characters."""
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def rewrite_ops(shown: str, target: str) -> tuple[int, str]:
    """Minimal edit from ``shown`` to ``target``: (backspaces, text to type).

    Backspaces never exceed ``len(shown)`` -- we only erase what we typed.
    """
    keep = common_prefix_len(shown, target)
    return len(shown) - keep, target[keep:]


def _norm(word: str) -> str:
    """Comparison key for a word: case and punctuation flips are not changes."""
    return re.sub(r"[^\w']", "", word.lower())


def stable_words(prev: str, cur: str) -> list[str]:
    """Words two consecutive hypotheses agree on, from the start (``cur``'s spelling).

    Compared case- and punctuation-insensitively: ``tiny`` flips "so" / "So," between
    passes, and an exact comparison froze the preview there for good (measured on a
    real 22 s clip: 6 of 40 words shown with exact, 26 with normalized).
    """
    out: list[str] = []
    for a, b in zip(prev.split(), cur.split()):
        if _norm(a) != _norm(b):
            break
        out.append(b)
    return out


def next_preview(shown: str, prev_hyp: str, hyp: str) -> str:
    """Calm mode: grow the preview only by words stable across two passes.

    The preview never shrinks or changes already-shown words while speaking;
    corrections wait for the final rewrite.
    """
    stable = stable_words(prev_hyp, hyp)
    shown_words = shown.split()
    head = [_norm(w) for w in stable[: len(shown_words)]]
    if len(stable) > len(shown_words) and head == [_norm(w) for w in shown_words]:
        return " ".join(shown_words + stable[len(shown_words):])
    return shown


def pcm_rms(pcm: bytes) -> float:
    """Full-scale RMS (0..1) of s16 little-endian mono PCM."""
    samples = array("h")
    samples.frombytes(pcm[: len(pcm) - len(pcm) % 2])
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        return 0.0
    return (sum(s * s for s in samples) / len(samples)) ** 0.5 / 32768.0


def wav_bytes(pcm: bytes) -> bytes:
    """Wrap s16 mono 16 kHz PCM in a WAV container (what voxtype POSTs)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm)
    return buf.getvalue()


def text_digest(text: str) -> str:
    """Short hash of a transcript, so parity can be checked without logging text."""
    return hashlib.sha256(text.encode()).hexdigest()[:12]


# --- session: preview loop + final rewrite ------------------------------------

Sink = Callable[[int, str], None]   # (backspaces, text to type)
Engine = Callable[[bytes], str]     # s16 PCM -> transcript


class Session:
    """One press-to-release utterance. Thread-safe ``feed``; ``start``/``stop``.

    ``stop`` stops the preview ticker and waits for any in-flight pass before
    the final pass, so the final never competes with a preview for the CPU and
    no preview op can land after the final rewrite.
    """

    def __init__(self, preview: Engine, final: Engine, sink: Sink, interval: float,
                 log: Callable[[str], None] = lambda _m: None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._preview, self._final, self._sink = preview, final, sink
        self._interval, self._log, self._clock = interval, log, clock
        self._lock = threading.Lock()
        self._pcm = bytearray()
        self._stop = threading.Event()
        self._ticker: threading.Thread | None = None
        self.shown = ""
        self._prev_hyp = ""
        self.stats: dict = {}

    def feed(self, chunk: bytes) -> None:
        with self._lock:
            room = int(MAX_CAPTURE_S * BYTES_PER_SEC) - len(self._pcm)
            if room > 0:
                self._pcm += chunk[:room]

    def _snapshot(self, seconds: float | None = None) -> bytes:
        with self._lock:
            if seconds is None:
                return bytes(self._pcm)
            n = int(seconds * BYTES_PER_SEC)
            return bytes(self._pcm[-n:])

    def _apply(self, target: str) -> tuple[int, str]:
        back, text = rewrite_ops(self.shown, target)
        if back or text:
            self._sink(back, text)
        self.shown = target
        return back, text

    def start(self) -> None:
        self._stop.clear()
        self.stats = {"previews": 0, "skipped": 0, "max_pass": 0.0}
        self._ticker = threading.Thread(target=self._run, name="dictate-preview", daemon=True)
        self._ticker.start()

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self.tick()

    def tick(self) -> None:
        """One preview pass (called by the ticker; public for tests)."""
        audio_s = len(self._snapshot()) / BYTES_PER_SEC
        if audio_s < MIN_AUDIO_S or pcm_rms(self._snapshot(GATE_WINDOW_S)) < MIN_SPEECH_RMS:
            self.stats["skipped"] += 1
            return
        t0 = self._clock()
        hyp = self._preview(self._snapshot(PREVIEW_WINDOW_S))
        took = self._clock() - t0
        if self._stop.is_set():  # released mid-pass: the final pass owns the text now
            return
        target = next_preview(self.shown, self._prev_hyp, hyp)
        self._prev_hyp = hyp
        back, text = self._apply(target)
        self.stats["previews"] += 1
        self.stats["max_pass"] = max(self.stats["max_pass"], took)
        self._log(f"preview audio={audio_s:.1f}s pass={took:.2f}s "
                  f"words={len(target.split())} back={back} typed={len(text)}")

    def stop(self) -> str:
        """Stop previews, run the final pass on the whole clip, rewrite. Returns final text."""
        t_release = self._clock()
        self._stop.set()
        if self._ticker is not None:
            self._ticker.join()
        waited = self._clock() - t_release
        pcm = self._snapshot()
        final = self._final(pcm) if pcm else ""
        back, text = self._apply(final)
        self.stats.update(audio=len(pcm) / BYTES_PER_SEC, wait=waited,
                          latency=self._clock() - t_release, back=back, typed=len(text),
                          words=len(final.split()), digest=text_digest(final))
        return final


# --- engine seams (lazy heavy imports) ----------------------------------------

def _preview_engine(model_name: str, language: str | None) -> Engine:
    """Fast in-memory pass: numpy array in, no temp file, no cross-pass context."""
    from .transcribe import _load_model
    try:
        import numpy as np
    except ImportError as e:
        raise DictateError("numpy missing - run `mise run dev`") from e
    model = _load_model(model_name)

    def run(pcm: bytes) -> str:
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        segments, _info = model.transcribe(
            audio, beam_size=PREVIEW_BEAM, vad_filter=True, language=language,
            condition_on_previous_text=False,
        )
        return " ".join(s.text.strip() for s in segments).strip()

    return run


def _final_engine(model_name: str, language: str | None) -> Engine:
    """Exactly `scribe serve`'s path: WAV bytes through ``serve._transcribe_bytes``."""
    from .serve import _transcribe_bytes
    from .transcribe import _load_model
    model = _load_model(model_name)
    lock = threading.Lock()
    return lambda pcm: _transcribe_bytes(model, wav_bytes(pcm), language, lock)


# --- input devices (stdlib evdev) ---------------------------------------------

def _has_key(bitmap: str, code: int) -> bool:
    """Test ``code`` in a /proc ``B: KEY=`` bitmap (hex words, most significant first)."""
    words = bitmap.split()
    bits = struct.calcsize("l") * 8  # the kernel prints unsigned longs, unpadded
    idx = len(words) - 1 - code // bits
    return 0 <= idx < len(words) and bool(int(words[idx], 16) >> (code % bits) & 1)


def find_keyboards(code: int, devices_text: str | None = None) -> list[str]:
    """``/dev/input/eventN`` paths of physical devices that have key ``code``."""
    if devices_text is None:
        devices_text = Path("/proc/bus/input/devices").read_text()
    found = []
    for block in devices_text.strip().split("\n\n"):
        sysfs = re.search(r"^S: Sysfs=(.*)$", block, re.M)
        handlers = re.search(r"^H: Handlers=(.*)$", block, re.M)
        keys = re.search(r"^B: KEY=(.*)$", block, re.M)
        if not (handlers and keys) or (sysfs and sysfs.group(1).startswith("/devices/virtual")):
            continue
        event = re.search(r"\bevent(\d+)\b", handlers.group(1))
        if event and _has_key(keys.group(1), code):
            found.append(f"/dev/input/event{event.group(1)}")
    return found


def parse_events(data: bytes) -> list[tuple[int, int, int]]:
    """Decode raw ``input_event`` records into (type, code, value)."""
    size = _EVENT.size
    return [_EVENT.unpack_from(data, i)[2:] for i in range(0, len(data) - size + 1, size)]


def watch_key(paths: list[str], code: int, on_down: Callable[[], None],
              on_up: Callable[[], None], stop: threading.Event) -> None:
    """Call ``on_down``/``on_up`` for ``code`` on any of ``paths`` (no grab; repeats ignored)."""
    try:
        fds = [os.open(p, os.O_RDONLY | os.O_NONBLOCK) for p in paths]
    except PermissionError as e:
        raise DictateError(f"cannot read {e.filename}: need the `input` group") from e
    try:
        while not stop.is_set():
            ready, _, _ = select.select(fds, [], [], 0.2)
            for fd in ready:
                try:
                    data = os.read(fd, _EVENT.size * 64)
                except BlockingIOError:
                    continue
                for etype, ecode, value in parse_events(data):
                    if etype == EV_KEY and ecode == code:
                        if value == 1:
                            on_down()
                        elif value == 0:
                            on_up()
    finally:
        for fd in fds:
            os.close(fd)


# --- audio ---------------------------------------------------------------------

class Recorder:
    """``pw-record`` raw PCM to stdout, fed into a session until ``stop``."""

    def __init__(self, sink: Callable[[bytes], None]) -> None:
        self._sink = sink
        self._proc: subprocess.Popen | None = None
        self._reader: threading.Thread | None = None

    def start(self) -> None:
        try:
            self._proc = subprocess.Popen(PW_RECORD, stdout=subprocess.PIPE,
                                          stderr=subprocess.DEVNULL)
        except FileNotFoundError as e:
            raise DictateError("pw-record not found (PipeWire tools)") from e
        assert self._proc.stdout is not None
        fd = self._proc.stdout.fileno()

        def pump() -> None:
            while True:
                chunk = os.read(fd, BYTES_PER_SEC // 10)  # up to ~100 ms
                if not chunk:
                    return
                self._sink(chunk)

        self._reader = threading.Thread(target=pump, name="dictate-audio", daemon=True)
        self._reader.start()

    def stop(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            self._proc.wait()
        if self._reader is not None:
            self._reader.join()


# --- entry point -----------------------------------------------------------------

def _log(msg: str) -> None:
    print(f"dictate: {msg}", file=sys.stderr, flush=True)


def dictate(dry_run: bool = False, preview_model: str | None = None,
            final_model: str | None = None, key: str | None = None,
            language: str | None = None, interval: float | None = None,
            save_clips: Path | None = None) -> None:
    """Run until Ctrl-C. Slice 1 supports ``dry_run`` only (ops logged, nothing typed)."""
    if not dry_run:
        raise DictateError("typing is not implemented yet (slice 2); run with --dry-run")
    code = _resolve_key(key)
    lang = _resolve_language(language)
    tick = _resolve_interval(interval)
    pname = _resolve_str(preview_model, "SCRIBE_DICTATE_PREVIEW_MODEL", DEFAULT_PREVIEW_MODEL)
    fname = _resolve_str(final_model, "SCRIBE_DICTATE_FINAL_MODEL", DEFAULT_FINAL_MODEL)
    paths = find_keyboards(code)
    if not paths:
        raise DictateError(f"no physical input device has key code {code}")
    _log(f"loading models preview={pname!r} final={fname!r} ...")
    from .transcribe import TranscribeError
    try:
        preview, final = _preview_engine(pname, lang), _final_engine(fname, lang)
    except TranscribeError as e:
        raise DictateError(str(e)) from e
    if save_clips is not None:
        save_clips.mkdir(parents=True, exist_ok=True)

    def sink(back: int, text: str) -> None:  # dry run: counts only
        _log(f"  op back={back} type={len(text)}")

    state: dict = {"session": None, "recorder": None}
    busy = threading.Lock()  # one utterance at a time

    def on_down() -> None:
        if state["session"] is not None or not busy.acquire(blocking=False):
            return
        session = Session(preview, final, sink, tick, log=_log)
        recorder = Recorder(session.feed)
        session.start()
        recorder.start()
        state.update(session=session, recorder=recorder)
        _log("recording")

    def on_up() -> None:
        session, recorder = state["session"], state["recorder"]
        if session is None:
            return
        state.update(session=None, recorder=None)

        def finish() -> None:
            try:
                recorder.stop()
                pcm = session._snapshot()
                session.stop()
                s = session.stats
                _log(f"final audio={s['audio']:.1f}s latency={s['latency']:.2f}s "
                     f"wait={s['wait']:.2f}s words={s['words']} back={s['back']} "
                     f"typed={s['typed']} previews={s['previews']} skipped={s['skipped']} "
                     f"max_pass={s['max_pass']:.2f}s digest={s['digest']}")
                if save_clips is not None and pcm:
                    clip = save_clips / f"{time.strftime('%Y%m%d-%H%M%S')}-{s['digest']}.wav"
                    clip.write_bytes(wav_bytes(pcm))
                    _log(f"clip saved {clip}")
            finally:
                busy.release()

        threading.Thread(target=finish, name="dictate-final", daemon=True).start()

    stop = threading.Event()
    _log(f"ready (dry run): hold key {code} on {', '.join(paths)}; Ctrl-C quits")
    try:
        watch_key(paths, code, on_down, on_up, stop)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
