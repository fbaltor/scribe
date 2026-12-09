"""Push-to-talk dictation with a live preview (``scribe dictate``).

Hold the trigger key and speak: every ``interval`` seconds the utterance so far
is re-transcribed with a fast model (``tiny``, beam 1) and the *stable* part of
the hypothesis -- words two consecutive passes agree on -- becomes the preview.
Release: the full clip goes through the exact path ``scribe serve`` uses
(``serve._transcribe_bytes``: ``base``, beam 5, VAD), and the preview is
rewritten into that final text with a minimal backspace-and-type diff.

Slice 2 (today): the trigger is read from evdev *without* grabbing, audio comes
from ``pw-record``, and the rewrite ops are typed through a long-lived ``dotool``
(``--dry-run`` only logs them). Because nothing is grabbed the trigger must be a
non-modifier key (default ``PAUSE``) and two guards apply: output waits while any
modifier is physically down, and any other key pressed mid-utterance *taints* the
session (no more preview, no final rewrite -- the cursor may have moved). Logs
are counts only, never text (dictation is private). The keyboard grab (Right
Ctrl) is slice 3; see ``~/.claude/plans/2026-11-29-scribe-dictate-live-preview.md``.

Input devices are read with the stdlib (``struct`` over ``/dev/input/event*``,
discovered via ``/proc/bus/input/devices``), so this stage adds no dependency;
the engines are lazy-imported inside the two ``_*_engine`` seam functions.
"""
from __future__ import annotations

import fcntl
import hashlib
import io
import os
import re
import select
import shutil
import struct
import subprocess
import sys
import threading
import time
import wave
from array import array
from collections.abc import Mapping
from pathlib import Path
from typing import Callable

DEFAULT_PREVIEW_MODEL = "tiny"
DEFAULT_FINAL_MODEL = "base"     # same as `scribe serve`, so the final text matches it
DEFAULT_KEY = "PAUSE"            # non-modifier: safe to type while held (no grab yet)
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
KEY_CODES = {"RIGHTCTRL": 97, "PAUSE": 119, "SCROLLLOCK": 70, "F8": 66, "F13": 183}
# Ctrl, Shift, Alt, Meta (left/right): held ones would turn typed text into shortcuts
MODIFIER_CODES = frozenset({29, 97, 42, 54, 56, 100, 125, 126})
KEY_MAX = 0x2FF
LED_CAPSL = 1                    # input-event-codes.h; LED_MAX = 0x0f
DOTOOL_KEYBOARD_NAME = "scribe-dictate dotool"
BACKSPACES_PER_LINE = 50
GATE_POLL_S = 0.02
# Output chunks: a chunk already written to dotool cannot be recalled (no grab
# yet), so these bound what can still land after a key press: up to 8 characters
# per in-flight chunk (up to 16 key presses with dead-key accents, ~0.1-0.2 s)
# or 4 backspaces. dotool has no delivery acknowledgement, so if dotool stalls,
# queued chunks can still land after a key press. Slice 3 (grab) removes this.
CHUNK_CHARS = 8                  # text: about a word, longer words split
BACK_CHUNK = 4                   # backspace run per chunk
SUPPORTED_KEYMAPS = ("us", "us+intl")
DOTOOL_START_CHECK_S = 0.3       # dotool dying this soon = startup failure (perms, env)
JOIN_S = 5.0                     # bounded joins at shutdown
# dotool timing, pinned at Typer start so the per-chunk delivery estimate holds
DOTOOL_KEYHOLD_MS, DOTOOL_KEYDELAY_MS = 8, 2      # `key` (backspace) presses
DOTOOL_TYPEHOLD_MS, DOTOOL_TYPEDELAY_MS = 8, 2    # `type` characters
DOTOOL_SLACK_S = 0.03            # pipe + scheduling margin per chunk
_EVENT = struct.Struct("llHHi")  # struct input_event: timeval, type, code, value

PW_RECORD = ["pw-record", "--raw", "--rate", str(RATE), "--channels", "1",
             "--format", "s16", "-"]


class DictateError(RuntimeError):
    """Dictation cannot start (no trigger device, engine missing, bad option)."""


class KeyStateError(DictateError):
    """``EVIOCGKEY`` failed: modifier state unknown, so the gate must fail closed."""

    def __init__(self, errno: int | None) -> None:
        super().__init__(f"key state unreadable (errno={errno})")
        self.errno = errno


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

Sink = Callable[[int, str], bool]   # (backspaces, text) -> delivered? (returns when typed)
# Gate: block until output is safe; arg = "cancelled?" predicate; False = cancelled
Gate = Callable[[Callable[[], bool]], bool]


def plan_chunks(back: int, text: str, size: int = CHUNK_CHARS,
                back_size: int = BACK_CHUNK) -> list[tuple[int, str]]:
    """Split one rewrite op into short chunks: backspace runs, then about a word each.

    Short chunks bound how much dotool types after the last gate/taint check.
    """
    chunks: list[tuple[int, str]] = []
    while back > 0:
        n = min(back, back_size)
        chunks.append((n, ""))
        back -= n
    for piece in re.findall(r"\s*\S+|\s+", text):
        chunks.extend((0, piece[i:i + size]) for i in range(0, len(piece), size))
    return chunks
Engine = Callable[[bytes], str]     # s16 PCM -> transcript


class Session:
    """One press-to-release utterance. Thread-safe ``feed``; ``start``/``stop``.

    ``stop`` stops the preview ticker and waits for any in-flight pass before
    the final pass, so the final never competes with a preview for the CPU and
    no preview op can land after the final rewrite.
    """

    def __init__(self, preview: Engine, final: Engine, sink: Sink, interval: float,
                 log: Callable[[str], None] = lambda _m: None,
                 clock: Callable[[], float] = time.monotonic,
                 gate: Gate = lambda _cancelled: True,
                 typable: frozenset[str] | None = None,
                 held: Callable[[], bool] = lambda: False,
                 fold: Callable[[str], str] = lambda text: text,
                 caps: Callable[[], bool] = lambda: False) -> None:
        self._preview, self._final, self._sink = preview, final, sink
        self._gate, self._typable, self._held = gate, typable, held
        self._fold, self._caps = fold, caps
        self._sending = False          # a chunk is being typed right now
        self._mod_during = False       # a modifier went down while it was
        self._t_release: float | None = None
        self._interval, self._log, self._clock = interval, log, clock
        self._lock = threading.Lock()
        self._pcm = bytearray()
        self._stop = threading.Event()
        self._ticker: threading.Thread | None = None
        self.shown = ""
        self._prev_hyp = ""
        self.tainted = False
        self.stats: dict = {}

    def taint(self, reason: str = "key pressed mid-utterance") -> None:
        """Stop editing for good: the cursor may have moved (or an op was lost)."""
        if not self.tainted:
            self.tainted = True
            self._log(f"tainted: {reason}; no further edits")

    def modifier_pressed(self) -> None:
        """A modifier key went down. Harmless between chunks (the gate waits for it);
        during a chunk it may have turned typed text into shortcuts."""
        if self._sending:
            self._mod_during = True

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

    def _apply(self, target: str, preview: bool = False) -> tuple[int, str]:
        """Rewrite ``shown`` toward ``target`` chunk by chunk; returns what was sent.

        Before every chunk: wait at the gate (cancelled by taint, or by release for a
        preview), then re-check. ``shown`` advances only by chunks actually sent, so
        an interrupted op leaves it equal to what the app received.
        """
        def cancelled() -> bool:
            return self.tainted or (preview and self._stop.is_set())

        if cancelled():
            return 0, ""
        # typing form of the target: ``shown`` holds folded text, so the diff
        # compares like with like for previews and the final alike
        back, text = rewrite_ops(self.shown, self._fold(target))
        if self._typable is not None and not set(text) <= self._typable:
            n = sum(1 for c in set(text) if c not in self._typable)
            if preview:   # skip this preview; the final may still be typable
                self._log(f"preview skipped: {n} untypable char kind(s)")
                return 0, ""
            self.taint(f"{n} untypable char kind(s) for the dotool keymap")
            return 0, ""
        sent_back, sent = 0, ""
        for b, t in plan_chunks(back, text):
            try:
                ok = self._gate(cancelled)
                # Caps Lock latched would invert the case of every letter typed;
                # toggling it off is itself a key press (which taints), so
                # waiting for it is pointless: taint now, type nothing
                if ok and self._caps():
                    self.taint("caps lock on")
                    break
            except KeyStateError as e:
                self.taint(str(e))
                break
            if not ok or cancelled():
                break
            self._mod_during, self._sending = False, True
            try:
                delivered = self._sink(b, t)
            except DictateError:
                self.taint("dotool failed")   # unknown how much landed
                raise
            finally:
                self._sending = False
            if not delivered:
                # nothing reached the app; any later backspace could erase text
                # this session never typed
                self.taint("output dropped")
                break
            self.shown = self.shown[: len(self.shown) - b] + t
            sent_back, sent = sent_back + b, sent + t
            # the chunk ran unguarded: a modifier during it may have turned keys
            # into shortcuts, so ``shown`` can no longer be trusted
            if self._mod_during:
                self.taint("modifier pressed during output")
                break
            try:
                if self._held():
                    self.taint("modifier down after output")
                    break
            except KeyStateError as e:
                self.taint(str(e))
                break
        return sent_back, sent

    def release(self) -> None:
        """Trigger released: stop previews now (cheap; safe from the key thread)."""
        if self._t_release is None:
            self._t_release = self._clock()
        self._stop.set()

    def join_preview(self, timeout: float) -> None:
        if self._ticker is not None:
            self._ticker.join(timeout)

    def start(self) -> None:
        self._stop.clear()
        self.stats = {"previews": 0, "skipped": 0, "max_pass": 0.0}
        self._ticker = threading.Thread(target=self._run, name="dictate-preview", daemon=True)
        self._ticker.start()

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self.tick()
            except DictateError as e:  # e.g. dotool died: stop previewing, keep the clip
                self._log(f"preview error: {e}")
                return

    def tick(self) -> None:
        """One preview pass (called by the ticker; public for tests)."""
        if self.tainted:
            return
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
        back, text = self._apply(target, preview=True)
        self.stats["previews"] += 1
        self.stats["max_pass"] = max(self.stats["max_pass"], took)
        self._log(f"preview audio={audio_s:.1f}s pass={took:.2f}s "
                  f"words={len(target.split())} back={back} typed={len(text)}")

    def stop(self) -> str:
        """Stop previews, run the final pass on the whole clip, rewrite. Returns final text."""
        self.release()
        t_release = self._t_release if self._t_release is not None else self._clock()
        if self._ticker is not None:
            self._ticker.join()
        waited = self._clock() - t_release
        pcm = self._snapshot()
        final = self._final(pcm) if pcm else ""
        back, text = self._apply(final)
        self.stats.update(audio=len(pcm) / BYTES_PER_SEC, wait=waited,
                          latency=self._clock() - t_release, back=back, typed=len(text),
                          words=len(final.split()), digest=text_digest(final),
                          tainted=self.tainted)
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

    # warm-up: the first pass after load was ~1.8 s vs ~0.45 s warm (slice 1)
    model.transcribe(np.zeros(RATE, dtype=np.float32), beam_size=PREVIEW_BEAM,
                     vad_filter=False, language=language or "en")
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


def _eviocgkey(length: int) -> int:
    """``EVIOCGKEY(len)``: read the device's currently-pressed key bitmap."""
    return (2 << 30) | (length << 16) | (ord("E") << 8) | 0x18


def _eviocgled(length: int) -> int:
    """``EVIOCGLED(len)``: read the device's LED bitmap (Caps Lock state)."""
    return (2 << 30) | (length << 16) | (ord("E") << 8) | 0x19


def bits_set(buf: bytes) -> set[int]:
    """Key codes set in a little-endian key bitmap."""
    return {i * 8 + b for i, byte in enumerate(buf) for b in range(8) if byte >> b & 1}


class Keyboards:
    """Physical keyboards read without a grab: trigger events, other keys, key state."""

    def __init__(self, paths: list[str]) -> None:
        self.paths = paths
        try:
            self.fds = [os.open(p, os.O_RDONLY | os.O_NONBLOCK) for p in paths]
        except PermissionError as e:
            raise DictateError(f"cannot read {e.filename}: need the `input` group") from e

    def keys_down(self) -> set[int]:
        """Keys down on any device. Raises ``KeyStateError``: never guess "none"."""
        down: set[int] = set()
        for fd in self.fds:
            buf = bytearray(KEY_MAX // 8 + 1)
            try:
                fcntl.ioctl(fd, _eviocgkey(len(buf)), buf)
            except OSError as e:
                raise KeyStateError(e.errno) from e
            down |= bits_set(bytes(buf))
        return down

    def modifiers_down(self) -> bool:
        return bool(self.keys_down() & MODIFIER_CODES)

    def caps_lock_on(self) -> bool:
        """Caps Lock LED lit on any device. Raises ``KeyStateError`` (fail closed)."""
        for fd in self.fds:
            buf = bytearray(8)
            try:
                fcntl.ioctl(fd, _eviocgled(len(buf)), buf)
            except OSError as e:
                raise KeyStateError(e.errno) from e
            if LED_CAPSL in bits_set(bytes(buf)):
                return True
        return False

    def watch(self, code: int, on_down: Callable[[], None], on_up: Callable[[], None],
              on_other: Callable[[int], None], stop: threading.Event,
              on_modifier: Callable[[int], None] = lambda _c: None) -> None:
        """Dispatch ``code`` down/up, other non-modifier key-downs/repeats and
        modifier key-downs, until ``stop``."""
        while not stop.is_set():
            ready, _, _ = select.select(self.fds, [], [], 0.2)
            for fd in ready:
                try:
                    data = os.read(fd, _EVENT.size * 64)
                except BlockingIOError:
                    continue
                for etype, ecode, value in parse_events(data):
                    dispatch_key(etype, ecode, value, code, on_down, on_up, on_other,
                                 on_modifier)

    def close(self) -> None:
        for fd in self.fds:
            os.close(fd)


def dispatch_key(etype: int, ecode: int, value: int, code: int,
                 on_down: Callable[[], None], on_up: Callable[[], None],
                 on_other: Callable[[int], None],
                 on_modifier: Callable[[int], None] = lambda _c: None) -> None:
    """Route one event: trigger down/up (its repeats ignored); other non-modifier
    presses *and* auto-repeats (a held key keeps typing) go to ``on_other``."""
    if etype != EV_KEY:
        return
    if ecode == code:
        if value == 1:
            on_down()
        elif value == 0:
            on_up()
    elif ecode in MODIFIER_CODES:
        if value == 1:
            on_modifier(ecode)
    elif value in (1, 2):
        on_other(ecode)


# --- typing (dotool) -----------------------------------------------------------

def dotool_lines(back: int, text: str) -> list[str]:
    """dotool commands for one rewrite op (text on one line; newlines -> spaces)."""
    lines = []
    while back > 0:
        n = min(back, BACKSPACES_PER_LINE)
        lines.append("key " + " ".join(["backspace"] * n))
        back -= n
    if text:
        lines.append("type " + text.replace("\r", " ").replace("\n", " "))
    return lines


def dotool_keymap(env: Mapping[str, str]) -> str | None:
    """The XKB layout dotool will map characters with (``None`` = its built-in ``us``).

    dotool turns each character into keycodes with *this* keymap; the compositor
    decodes them with the desktop's. On a mismatch (desktop ``us+intl``, dotool
    ``us``) apostrophes/quotes land on dead keys and accents are skipped, so the
    app's text drifts from ``shown`` and a later backspace count is wrong.
    """
    layout = env.get("DOTOOL_XKB_LAYOUT") or env.get("XKB_DEFAULT_LAYOUT")
    variant = env.get("DOTOOL_XKB_VARIANT") or env.get("XKB_DEFAULT_VARIANT")
    if not layout:
        return None
    return f"{layout}+{variant}" if variant else layout


def _resolve_dotool() -> str:
    found = _env("SCRIBE_DICTATE_DOTOOL") or shutil.which("dotool")
    if not found:
        raise DictateError("dotool not found: put it on PATH or set SCRIBE_DICTATE_DOTOOL")
    return found


UNTYPABLE_MARK = "impossible character"   # dotool's warning when the keymap lacks a char

_ASCII = frozenset(chr(c) for c in range(0x20, 0x7F))
# Latin letters dotool reaches on us+intl: AltGr level (á é í ó ú ç ...) or a dead
# key its table knows (ã õ ñ ê ...); checked against xkeyboard-config symbols/us
# "intl" and dotool 1.6 keys.go DeadKeyResults
_INTL = frozenset("áéíóúàèìòùâêîôûãõñäëïöüçÁÉÍÓÚÀÈÌÒÙÂÊÎÔÛÃÕÑÄËÏÖÜÇ"
                  # curly quotes, AltGr levels of symbols/us "intl": AE09/AE10
                  # (level 3) and AD11/AD12 (level 4); found by dotool's getChord
                  "\u2018\u2019\u201c\u201d")
# typing-only folds for punctuation no supported keymap can type (both keymaps)
_FOLDS = str.maketrans({"\u2013": "-", "\u2014": "-", "\u2026": "..."})


def fold_for_typing(text: str) -> str:
    """Typing form of a transcript: en/em dash -> ``-``, ellipsis -> ``...``.

    Applied to previews and the final before the diff; logs and the digest keep
    the transcript as transcribed (``scribe serve`` parity).
    """
    return text.translate(_FOLDS)


def typable_chars(keymap: str | None) -> frozenset[str]:
    """Characters safe to send for a supported, explicitly named dotool keymap.

    Conservative: printable ASCII on ``us``, plus listed accents on ``us+intl``.
    Tab and newline are excluded on purpose (they move focus / submit). Any other
    keymap (including dotool's unnamed default) raises: ASCII is not typable on
    every layout (``ru`` lacks Latin letters), so nothing is assumed.
    """
    if keymap == "us":
        return _ASCII
    if keymap == "us+intl":
        return _ASCII | _INTL
    raise DictateError(f"unsupported dotool keymap {keymap!r}; "
                       f"supported: {', '.join(SUPPORTED_KEYMAPS)}")


def require_keymap(env: Mapping[str, str]) -> str:
    """Typing mode only: the dotool keymap must be named and supported."""
    keymap = dotool_keymap(env)
    if keymap is None:
        raise DictateError(
            "set the dotool keymap to match the desktop layout, e.g. "
            "DOTOOL_XKB_LAYOUT=us DOTOOL_XKB_VARIANT=intl (supported: "
            f"{', '.join(SUPPORTED_KEYMAPS)}; a variant needs a layout)")
    if keymap not in SUPPORTED_KEYMAPS:
        raise DictateError(f"dotool keymap {keymap!r} is not supported "
                           f"(DOTOOL_XKB_LAYOUT/DOTOOL_XKB_VARIANT); supported: "
                           f"{', '.join(SUPPORTED_KEYMAPS)}")
    return keymap


def dotool_seconds(back: int, text: str) -> float:
    """Estimated dotool time for one chunk with the pinned timing (dead keys = 2 presses)."""
    key_s = (DOTOOL_KEYHOLD_MS + DOTOOL_KEYDELAY_MS) / 1000
    char_s = (DOTOOL_TYPEHOLD_MS + DOTOOL_TYPEDELAY_MS) / 1000
    presses = sum(1 if c in _ASCII else 2 for c in text)
    return back * key_s + presses * char_s + DOTOOL_SLACK_S


def drain_dotool_stderr(stream, on_untypable: Callable[[], None],
                        log: Callable[[str], None],
                        typed: Callable[[], bool] = lambda: True) -> None:
    """Read dotool's stderr to EOF. Once a ``type`` command was sent its lines can
    quote transcript characters, so from then on they are only counted (and
    untypable-char warnings reported). Lines before that are startup messages
    (permissions, keymap) and are forwarded verbatim."""
    for n, line in enumerate(stream, 1):
        if not typed():
            log(f"dotool: {line.rstrip()}")
        elif UNTYPABLE_MARK in line:
            on_untypable()
            log(f"dotool warning ({n}, untypable char)")
        else:
            log(f"dotool warning ({n})")


class Typer:
    """One long-lived dotool: its virtual keyboard exists before the first op.

    ``send`` returns once the chunk has (by estimate) finished typing, so callers
    can re-check the gate and taint between chunks. stderr is captured, never
    inherited (see ``drain_dotool_stderr``).
    """

    def __init__(self, binary: str, on_warning: Callable[[], None] = lambda: None,
                 log: Callable[[str], None] = lambda _m: None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        env = dict(os.environ)
        env.setdefault("DOTOOL_KEYBOARD_NAME", DOTOOL_KEYBOARD_NAME)
        try:
            self._proc = subprocess.Popen([binary], stdin=subprocess.PIPE,
                                          stderr=subprocess.PIPE, text=True, env=env)
        except OSError as e:
            raise DictateError(f"cannot start dotool ({binary}): {e}") from e
        self._lock = threading.Lock()
        self._sleep = sleep
        self._typed = False      # a `type` command was sent: stderr may quote text
        self._stderr = threading.Thread(
            target=drain_dotool_stderr,
            args=(self._proc.stderr, on_warning, log, lambda: self._typed),
            name="dictate-dotool-stderr", daemon=True)
        self._stderr.start()
        try:
            code = self._proc.wait(timeout=DOTOOL_START_CHECK_S)
        except subprocess.TimeoutExpired:
            code = None          # still running: started fine
        if code is not None:
            self._stderr.join(1.0)   # its reason is logged (verbatim) first
            raise DictateError(f"dotool exited at startup (code {code}); see its message "
                               "above (uinput group? keymap env?)")
        self._write([f"keydelay {DOTOOL_KEYDELAY_MS}", f"keyhold {DOTOOL_KEYHOLD_MS}",
                     f"typedelay {DOTOOL_TYPEDELAY_MS}", f"typehold {DOTOOL_TYPEHOLD_MS}"])

    def _write(self, lines: list[str]) -> None:
        stdin = self._proc.stdin
        assert stdin is not None
        try:
            for line in lines:
                stdin.write(line + "\n")
            stdin.flush()
        except BrokenPipeError as e:
            raise DictateError("dotool exited") from e
        except ValueError as e:   # stdin closed under us (shutdown)
            raise DictateError("dotool closed") from e

    def send(self, back: int, text: str) -> None:
        with self._lock:
            if text:
                self._typed = True
            self._write(dotool_lines(back, text))
            self._sleep(dotool_seconds(back, text))

    def close(self) -> None:
        """Close after any in-flight chunk (bounded), then reap dotool."""
        locked = self._lock.acquire(timeout=JOIN_S)
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
        except BrokenPipeError:
            pass
        finally:
            if locked:
                self._lock.release()
        self._proc.wait()


def make_sink(typer: Typer | None, log: Callable[[str], None]) -> Sink:
    """Chunk sink: log counts (dry run, ``typer`` None) or type and wait for it."""
    def sink(back: int, text: str) -> bool:
        if typer is None:
            log(f"  op back={back} type={len(text)}")
        else:
            typer.send(back, text)
        return True

    return sink


def wait_modifiers_clear(modifiers_down: Callable[[], bool],
                         cancelled: Callable[[], bool] = lambda: False,
                         sleep: Callable[[float], None] = time.sleep,
                         poll: float = GATE_POLL_S) -> bool:
    """Output gate: block while a modifier is held -- no timeout. False = cancelled.

    ``modifiers_down`` may raise ``KeyStateError`` (unknown state): fail closed.
    """
    while modifiers_down():
        if cancelled():
            return False
        sleep(poll)
    return not cancelled()


def make_gate(modifiers_down: Callable[[], bool], shutdown: threading.Event,
              poll: float = GATE_POLL_S) -> Gate:
    """The session gate: modifier wait, also cancelled by process shutdown."""
    def gate(cancelled: Callable[[], bool]) -> bool:
        return wait_modifiers_clear(modifiers_down,
                                    lambda: shutdown.is_set() or cancelled(), poll=poll)

    return gate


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
    """Run until Ctrl-C: type previews + final via dotool (``dry_run``: log ops only)."""
    code = _resolve_key(key)
    if code in MODIFIER_CODES and not dry_run:
        raise DictateError("a modifier trigger needs the keyboard grab (slice 3); "
                           "use a non-modifier key such as PAUSE, or --dry-run")
    lang = _resolve_language(language)
    tick = _resolve_interval(interval)
    pname = _resolve_str(preview_model, "SCRIBE_DICTATE_PREVIEW_MODEL", DEFAULT_PREVIEW_MODEL)
    fname = _resolve_str(final_model, "SCRIBE_DICTATE_FINAL_MODEL", DEFAULT_FINAL_MODEL)
    keymap = None
    if not dry_run:   # typing preconditions: fail before opening anything
        keymap = require_keymap(os.environ)
        active = _voxtype_active()
        if active:
            raise DictateError("voxtype is active (two typists would interleave); "
                               "run `vox off` first")
        if active is None:
            _log("voxtype state unknown (systemctl unavailable): make sure it is off")
    paths = find_keyboards(code)
    if not paths:
        raise DictateError(f"no physical input device has key code {code}")
    keyboards = Keyboards(paths)
    # "session": held trigger (None after release); "live": press until the final
    # rewrite has finished typing -- a key pressed while the final pass or its
    # typing runs must taint too
    state: dict = {"session": None, "recorder": None, "live": None, "finisher": None}

    def taint_live(reason: str) -> None:
        session = state["live"]
        if session is not None:
            session.taint(reason)

    typer = None
    if not dry_run:
        typer = Typer(_resolve_dotool(),
                      on_warning=lambda: taint_live("dotool could not type a char"),
                      log=_log)
        _log(f"dotool keymap: {keymap}")
    _log(f"loading models preview={pname!r} final={fname!r} ...")
    from .transcribe import TranscribeError
    try:
        preview, final = _preview_engine(pname, lang), _final_engine(fname, lang)
    except TranscribeError as e:
        raise DictateError(str(e)) from e
    if save_clips is not None:
        save_clips.mkdir(parents=True, exist_ok=True)

    stop = threading.Event()   # process shutdown: also cancels a gate wait
    sink = make_sink(typer, _log)
    # dry run keeps slice-1 semantics: no modifier gate (a held Right Ctrl trigger
    # would block it forever) and no keymap check; ops are only logged
    gate: Gate = (lambda _c: True) if typer is None else make_gate(keyboards.modifiers_down, stop)
    typable = None if keymap is None else typable_chars(keymap)
    held = (lambda: False) if typer is None else keyboards.modifiers_down
    caps = (lambda: False) if typer is None else keyboards.caps_lock_on
    fold = (lambda text: text) if typer is None else fold_for_typing
    busy = threading.Lock()  # one utterance at a time

    def on_down() -> None:
        if state["session"] is not None or not busy.acquire(blocking=False):
            return
        session = Session(preview, final, sink, tick, log=_log, gate=gate, typable=typable,
                          held=held, fold=fold, caps=caps)
        recorder = Recorder(session.feed)
        session.start()
        recorder.start()
        state.update(session=session, recorder=recorder, live=session)
        _log("recording")

    def on_other(_code: int) -> None:
        taint_live("key pressed mid-utterance")

    def on_modifier(_code: int) -> None:
        session = state["live"]
        if session is not None:
            session.modifier_pressed()

    def on_up() -> None:
        session, recorder = state["session"], state["recorder"]
        if session is None:
            return
        state.update(session=None, recorder=None)
        session.release()   # stop previews before anything slow (recorder.stop)

        def finish() -> None:
            try:
                recorder.stop()
                pcm = session._snapshot()
                session.stop()
                s = session.stats
                _log(f"final audio={s['audio']:.1f}s latency={s['latency']:.2f}s "
                     f"wait={s['wait']:.2f}s words={s['words']} back={s['back']} "
                     f"typed={s['typed']} previews={s['previews']} skipped={s['skipped']} "
                     f"max_pass={s['max_pass']:.2f}s tainted={int(s['tainted'])} "
                     f"digest={s['digest']}")
                if save_clips is not None and pcm:
                    clip = save_clips / f"{time.strftime('%Y%m%d-%H%M%S')}-{s['digest']}.wav"
                    clip.write_bytes(wav_bytes(pcm))
                    _log(f"clip saved {clip}")
            except DictateError as e:
                _log(f"error: {e}")
            finally:
                state["live"] = None
                busy.release()

        finisher = threading.Thread(target=finish, name="dictate-final", daemon=True)
        state["finisher"] = finisher
        finisher.start()

    mode = "dry run" if dry_run else "typing"
    _log(f"ready ({mode}): hold key {code} on {', '.join(paths)}; Ctrl-C quits")
    try:
        keyboards.watch(code, on_down, on_up, on_other, stop, on_modifier=on_modifier)
    except KeyboardInterrupt:
        pass
    finally:
        _shutdown(state, stop, keyboards, typer)


def _shutdown(state: dict, stop: threading.Event, keyboards: Keyboards,
              typer: Typer | None) -> None:
    """Exit in order: no further edits (no final rewrite), stop and reap capture,
    join workers (bounded), then close the devices they use."""
    stop.set()                       # cancels any gate wait
    live, session, recorder = state["live"], state["session"], state["recorder"]
    if live is not None:
        live.taint("shutdown")
    if session is not None:          # trigger still held
        session.release()
    if recorder is not None:
        try:
            recorder.stop()
        except OSError as e:
            _log(f"recorder stop failed (errno={e.errno})")
    if session is not None:
        session.join_preview(JOIN_S)
    finisher = state["finisher"]
    if finisher is not None:
        finisher.join(JOIN_S)
    keyboards.close()
    if typer is not None:
        typer.close()


def _voxtype_active() -> bool | None:
    """Is the voxtype user unit active? None = cannot tell (no systemctl)."""
    try:
        out = subprocess.run(["systemctl", "--user", "is-active", "voxtype"],
                             capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return out.strip() == "active"
