"""Offline replay of ``scribe dictate`` on a saved clip -- a developer tool.

Feeds a WAV through the real :class:`scribe.dictate.Session` in *simulated* real
time: the clip is "spoken" at 1x, the preview ticker fires ``interval`` seconds
after the previous pass ended (as ``Session._run`` does), each pass takes its
real measured engine time, and release happens when the clip ends. A fake sink
records the rewrite ops instead of typing.

Output is counts only (words, positions, seconds, word-error rates): clips are
private dictation. ``--show-text`` prints hypotheses to the terminal for local
debugging; nothing here ever writes text to a file.

Preview *policies* (how hypotheses become shown words) are pure functions over
the recorded hypothesis sequence, so every policy is scored against the same
passes without re-running the engine. Engine options (preview model, prefix
forcing, interval, final beam/prompt) need a re-run.

Usage::

    python -m scribe.dictate_replay recordings/dictate-clips/X.wav [--runs 3]
    python -m scribe.dictate_replay X.wav --preview-model base --interval 0.4
    python -m scribe.dictate_replay X.wav --final-beam 1 --reference-model large-v3

Why not a ``scribe dictate --replay`` flag: this has a dozen experiment knobs
and is not a pipeline stage; keeping it out of the user CLI keeps ``scribe -h``
honest. Engines are lazy-imported in ``_engines`` (the one seam), so the module
imports with the stdlib only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from . import dictate as d

# (shown, hypotheses so far, slid=window has slid) -> target
Policy = Callable[..., str]


class ReplayError(RuntimeError):
    """Replay cannot run (bad clip, engine missing)."""


# --- clip -----------------------------------------------------------------------

def read_clip(path: Path) -> bytes:
    """s16 mono 16 kHz PCM from a WAV (the format ``--save-clips`` writes)."""
    try:
        with wave.open(str(path), "rb") as w:
            fmt = (w.getnchannels(), w.getsampwidth(), w.getframerate())
            if fmt != (1, 2, d.RATE):
                raise ReplayError(f"{path}: need mono s16 {d.RATE} Hz, got {fmt}")
            return w.readframes(w.getnframes())
    except (OSError, wave.Error, EOFError) as e:
        raise ReplayError(f"cannot read {path}: {e}") from e


# --- word metrics (pure) --------------------------------------------------------

def words(text: str) -> list[str]:
    return text.split()


def first_disagreement(a: list[str], b: list[str]) -> int | None:
    """Index of the first word where ``a`` and ``b`` differ (normalized like calm
    mode); ``None`` if one is a prefix of the other."""
    for i, (x, y) in enumerate(zip(a, b)):
        if d._norm(x) != d._norm(y):
            return i
    return None


def word_errors(ref: str, hyp: str) -> tuple[int, int]:
    """(edit distance in normalized words, reference length) -- for WER."""
    r = [d._norm(w) for w in words(ref)]
    h = [d._norm(w) for w in words(hyp)]
    r = [w for w in r if w]
    h = [w for w in h if w]
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hw in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw))
        prev = cur
    return prev[-1], len(r)


# --- preview policies (pure) ----------------------------------------------------

def policy_calm(shown: str, hyps: list[str], slid: bool = False) -> str:
    """The calm rule (``--preview-mode calm``): ``dictate.next_preview`` on the
    last two passes."""
    prev = hyps[-2] if len(hyps) > 1 else ""
    return d.next_preview(shown, prev, hyps[-1])


def policy_tail(shown: str, hyps: list[str], slid: bool = False) -> str:
    """Like calm, but agreement is only required *after* the shown words: a pass
    that rewords an already-shown word no longer blocks growth."""
    if len(hyps) < 2:
        return shown
    n = len(words(shown))
    prev, cur = words(hyps[-2])[n:], words(hyps[-1])[n:]
    grow = []
    for a, b in zip(prev, cur):
        if d._norm(a) != d._norm(b):
            break
        grow.append(b)
    return " ".join(words(shown) + grow)


def policy_agree2of3(shown: str, hyps: list[str], slid: bool = False) -> str:
    """Grow past the shown words by words the latest pass shares, position by
    position, with *either* of the two passes before it (2-of-3 agreement): one
    flipped pass no longer resets agreement."""
    if len(hyps) < 2:
        return shown
    n = len(words(shown))
    cur = words(hyps[-1])[n:]
    olders = [words(h)[n:] for h in hyps[-3:-1]]
    grow = []
    for i, w in enumerate(cur):
        if not any(i < len(o) and d._norm(o[i]) == d._norm(w) for o in olders):
            break
        grow.append(w)
    return " ".join(words(shown) + grow)


def make_policy_holdback(k: int) -> Policy:
    """Show the latest pass minus its last ``k`` words (no two-pass agreement);
    never shrink, never change shown words."""
    def policy(shown: str, hyps: list[str], slid: bool = False) -> str:
        sw, cur = words(shown), words(hyps[-1])
        return " ".join(sw + cur[len(sw): max(len(sw), len(cur) - k)])
    return policy


def policy_revise(shown: str, hyps: list[str], slid: bool = False) -> str:
    """Today's live default: ``dictate.revise_preview`` (live rewrite, window)."""
    return d.revise_preview(shown, hyps[-2] if len(hyps) > 1 else "", hyps[-1], slid=slid)


POLICIES: dict[str, Policy] = {
    "revise": policy_revise,
    "calm": policy_calm,
    "tail": policy_tail,
    "agree2of3": policy_agree2of3,
    "holdback1": make_policy_holdback(1),
    "holdback2": make_policy_holdback(2),
    "holdback3": make_policy_holdback(3),
}


# --- simulation -----------------------------------------------------------------

@dataclass
class Tick:
    t: float                 # simulated seconds since press, at the end of the pass
    audio_s: float           # audio fed before the pass
    pass_s: float            # measured engine time (0 when skipped)
    ran: bool                # the engine ran (speech gate passed)
    hyp_words: int = 0
    shown_words: int = 0
    dropped: bool = False            # runaway pass, dropped by Session.tick
    zratio: float = 0.0              # text compression ratio (whisper's loop signal)
    audio_after_s: float = 0.0       # audio fed when the pass returned (capture runs on)
    first_diff: int | None = None    # vs the previous hypothesis
    shown_diff: int | None = None    # where this hypothesis contradicts shown words


@dataclass
class Replay:
    clip_s: float
    ticks: list[Tick] = field(default_factory=list)
    hyps: list[str] = field(default_factory=list)       # text: never written out
    hyp_times: list[float] = field(default_factory=list)
    hyp_slid: list[bool] = field(default_factory=list)   # window had slid (live signal)
    final: str = ""                                      # text: never written out
    final_s: float = 0.0     # final engine time
    wait_s: float = 0.0      # in-flight preview still running at release
    final_back: int = 0
    final_typed: int = 0
    final_typing_s: float = 0.0  # estimated dotool time of the release rewrite
    preview_back: int = 0    # chars erased while speaking (churn)
    shown_chars_at_release: int = 0
    first_typed_t: float | None = None   # sim time of the first preview text typed
    keymap: str | None = None
    preview_typed: int = 0
    shown_at_release: int = 0

    @property
    def final_latency(self) -> float:
        return self.wait_s + self.final_s


def simulate(pcm: bytes, preview: Callable[[bytes, str], str], final: Callable[[bytes], str],
             interval: float, show_text: Callable[[str], None] | None = None,
             timer: Callable[[], float] = time.perf_counter,
             policy: Callable[..., str] | None = None,
             keymap: str | None = "us+intl",
             feed_probe: dict | None = None) -> Replay:
    """Run the real ``Session`` on ``pcm`` in simulated real time.

    ``preview(pcm, shown)`` gets the currently shown text (for prefix-forcing
    experiments; the live engine ignores it).
    """
    dur = len(pcm) / d.BYTES_PER_SEC
    rep = Replay(clip_s=dur)
    ops: list[tuple[int, str]] = []
    clock = {"t": 0.0}
    fed = {"b": 0}
    session: d.Session

    def feed_to(t: float) -> None:
        """Feed the clip up to simulated time ``t``: live, the capture thread keeps
        feeding the Session while the engine runs and while dotool types."""
        upto = min(len(pcm), int(t * d.RATE) * 2)
        if upto > fed["b"]:
            session.feed(pcm[fed["b"]:upto])
            fed["b"] = upto
            if feed_probe is not None:     # diagnostics/tests: bytes fed so far
                feed_probe["b"] = upto

    def engine(window: bytes) -> str:
        slid = len(session._snapshot()) > len(window)   # the tick's own snapshot
        t0 = timer()
        hyp = preview(window, session.shown)
        took = timer() - t0
        clock["t"] += took
        feed_to(clock["t"])
        cur = words(hyp)
        tick = rep.ticks[-1]
        tick.pass_s, tick.ran, tick.hyp_words = took, True, len(cur)
        tick.audio_after_s = fed["b"] / d.BYTES_PER_SEC
        tick.zratio = round(d.compression_ratio(hyp), 2)
        if d.is_runaway(hyp, len(window) / d.BYTES_PER_SEC):
            tick.dropped = True        # Session drops it: policies never see it
            if clock["t"] >= dur:
                session.release()
            return hyp
        tick.first_diff = first_disagreement(words(rep.hyps[-1]), cur) if rep.hyps else None
        tick.shown_diff = first_disagreement(words(session.shown), cur)
        rep.hyps.append(hyp)
        rep.hyp_times.append(clock["t"])
        rep.hyp_slid.append(slid)           # as Session.tick: before the pass
        if show_text is not None:
            show_text(f"[{clock['t']:5.1f}s] {hyp}")
        if clock["t"] >= dur:          # released mid-pass: Session discards it
            session.release()
        return hyp

    def sink(back: int, text: str) -> bool:
        if text and rep.first_typed_t is None:
            rep.first_typed_t = clock["t"]
        ops.append((back, text))
        # live, Typer.send sleeps this long on the ticker thread: the next tick
        # starts `interval` after the typing ends, and a release mid-op cancels
        # the remaining preview chunks (the modifier gate never waits here)
        clock["t"] += d.dotool_seconds(back, text)
        feed_to(clock["t"])
        if clock["t"] >= dur and not session._stop.is_set():
            session.release()
        return True

    session = d.Session(engine, final, sink, interval,
                        policy=policy,
                        # typing mode's character set and folds, so counts match live
                        typable=d.typable_chars(keymap) if keymap else None,
                        fold=d.fold_for_typing if keymap else (lambda text: text))
    rep.keymap = keymap
    session.stats = {"previews": 0, "skipped": 0, "max_pass": 0.0}
    pass_end = 0.0               # when the last pass finished (sim time)
    while True:
        clock["t"] += interval
        if clock["t"] >= dur:    # released while the ticker was idle
            break
        feed_to(clock["t"])
        rep.ticks.append(Tick(t=clock["t"], audio_s=fed["b"] / d.BYTES_PER_SEC, pass_s=0.0,
                              ran=False))
        session.tick()
        pass_end = clock["t"]
        rep.ticks[-1].t = clock["t"]
        rep.ticks[-1].shown_words = len(words(session.shown))
        if session._stop.is_set():
            break
    rep.wait_s = max(0.0, pass_end - dur)   # an in-flight pass delays the final
    rep.shown_at_release = len(words(session.shown))
    rep.shown_chars_at_release = len(session.shown)
    feed_to(dur)
    session.release()
    n_ops = len(ops)
    for b, t in ops:
        rep.preview_back += b
        rep.preview_typed += len(t)
    t0 = timer()
    rep.final = session.stop()
    rep.final_s = timer() - t0
    for b, t in ops[n_ops:]:         # the sink sees one call per chunk
        rep.final_back += b
        rep.final_typed += len(t)
        rep.final_typing_s += d.dotool_seconds(b, t)
    return rep


# --- scoring --------------------------------------------------------------------

def score_policy(rep: Replay, policy: Policy) -> dict:
    """Estimate of ``policy`` on the recorded passes.

    Like the Session: each pass's rewrite is typed chunk by chunk, each chunk
    taking ``dotool_seconds``; the next pass cannot start before the typing ends;
    chunks not sent by release are cancelled; a pass landing after release is
    dropped; typing guards (fold, untypable words hidden) and the slide signal are
    the Session's. Still an estimate for any policy other than the run's own: its
    hypotheses were decoded at the run's pass times. The Session's own counts in
    ``simulate`` are authoritative."""
    fold = d.fold_for_typing if rep.keymap else (lambda text: text)
    typable = d.typable_chars(rep.keymap) if rep.keymap else None
    shown, first_word_t, growth_t = "", None, [0.0]
    curve: list[tuple[float, int]] = []
    backlog_sum, n = 0, 0
    preview_back = preview_typed = rewrite_ticks = 0
    busy_until = 0.0
    for i, t in enumerate(rep.hyp_times):
        t = max(t, busy_until)
        if t >= rep.clip_s:            # discarded: landed after release
            break
        slid = rep.hyp_slid[i] if i < len(rep.hyp_slid) else False
        target, _hidden = d.preview_typing_form(policy(shown, rep.hyps[: i + 1], slid=slid),
                                                fold, typable)
        back, typed = d.rewrite_ops(shown, target)
        before = len(words(shown))
        clock = t
        erased = False
        for b, txt in d.plan_chunks(back, typed):
            if clock >= rep.clip_s:    # released: the rest of the op is cancelled
                break
            if txt and first_word_t is None:
                first_word_t = clock
            shown = shown[: len(shown) - b] + txt
            preview_back += b
            preview_typed += len(txt)
            erased = erased or b > 0
            clock += d.dotool_seconds(b, txt)
        busy_until = clock
        rewrite_ticks += erased
        if len(words(shown)) > before:
            growth_t.append(t)
        curve.append((round(t, 2), len(words(shown))))
        backlog_sum += max(0, len(words(rep.hyps[i])) - len(words(shown)))
        n += 1
    growth_t.append(rep.clip_s)
    final_w = words(rep.final)
    keep = d.common_prefix_len(shown, rep.final)
    errs, n_shown = word_errors(" ".join(final_w[: len(words(shown))]), shown)
    return {
        # how wrong the preview was, judged by the final it gets rewritten into
        "shown_wer_vs_final": round(errs / n_shown, 3) if n_shown else None,
        "first_word_s": None if first_word_t is None else round(first_word_t, 2),
        "shown_at_release": len(words(shown)),
        "final_words": len(final_w),
        "longest_freeze_s": round(max(b - a for a, b in zip(growth_t, growth_t[1:])), 2),
        "mean_backlog_words": round(backlog_sum / n, 1) if n else 0.0,
        "final_backspaces": len(shown) - keep,
        # churn while speaking: chars erased by previews, and passes that erased any
        "preview_backspaces": preview_back,
        "preview_typed": preview_typed,
        "rewrite_ticks": rewrite_ticks,
        "passes": n,
        "curve": curve,
    }


def tick_rows(rep: Replay) -> list[dict]:
    return [asdict(t) for t in rep.ticks]


# --- engines (the one seam: heavy imports here only) ----------------------------

def _engines(preview_model: str, final_model: str, language: str | None,
             preview_beam: int, prefix: bool, final_beam: int, final_prompt: str | None,
             final_exact: bool, temp0: bool = True,
             ) -> tuple[Callable[[bytes, str], str], Callable[[bytes], str]]:
    """(preview, final) engines. ``final_exact`` = scribe serve's own path;
    ``temp0`` = the live preview decode (``dictate.PREVIEW_TEMPERATURES``, loop-only
    fallback); False = faster-whisper's default sampled fallback (pre-tune-2)."""
    fallback = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]   # faster-whisper's default schedule
    live_temps = list(d.PREVIEW_TEMPERATURES)   # live: loop-only fallback
    from .transcribe import TranscribeError, _load_model
    try:
        import numpy as np
    except ImportError as e:
        raise ReplayError("numpy missing - run `mise run dev`") from e
    try:
        pmodel = _load_model(preview_model)
        fmodel = pmodel if final_model == preview_model else _load_model(final_model)
    except TranscribeError as e:
        raise ReplayError(str(e)) from e

    def audio(pcm: bytes):
        return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0

    def run_preview(pcm: bytes, shown: str) -> str:
        segments, _ = pmodel.transcribe(audio(pcm), beam_size=preview_beam, vad_filter=True,
                                        language=language, condition_on_previous_text=False,
                                        prefix=shown if prefix and shown else None,
                                        temperature=live_temps if temp0 else fallback,
                                        log_prob_threshold=None if temp0 else -1.0,
                                        no_speech_threshold=None if temp0 else 0.6)
        if not temp0:
            return " ".join(s.text.strip() for s in segments).strip()
        # the live preview's hand-applied no-speech skip (dictate._preview_engine)
        return " ".join(s.text.strip() for s in segments
                        if not (s.no_speech_prob > d.NO_SPEECH_THRESHOLD
                                and s.avg_logprob <= d.LOG_PROB_THRESHOLD)).strip()

    # warm-up, as the live preview engine does
    pmodel.transcribe(np.zeros(d.RATE, dtype=np.float32), beam_size=preview_beam,
                      vad_filter=False, language=language or "en")

    def run_final(pcm: bytes) -> str:
        segments, _ = fmodel.transcribe(audio(pcm), beam_size=final_beam, vad_filter=True,
                                        language=language, initial_prompt=final_prompt)
        return " ".join(s.text.strip() for s in segments).strip()

    if final_exact:
        return run_preview, d._final_engine(final_model, language)
    return run_preview, run_final


def _reference(model_name: str, pcm: bytes, language: str | None) -> str:
    """A slow, stronger transcript to score finals against (text stays in memory)."""
    import numpy as np

    from .transcribe import _load_model
    model = _load_model(model_name)
    segments, _ = model.transcribe(np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
                                   / 32768.0, beam_size=5, vad_filter=True, language=language)
    return " ".join(s.text.strip() for s in segments).strip()


# --- CLI ------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m scribe.dictate_replay",
                                description="Replay saved dictation clips offline "
                                            "(counts only unless --show-text).")
    p.add_argument("clips", nargs="+", type=Path)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--interval", type=float, default=d.DEFAULT_INTERVAL)
    p.add_argument("--language", default=d.DEFAULT_LANGUAGE)
    p.add_argument("--preview-model", default=d.DEFAULT_PREVIEW_MODEL)
    p.add_argument("--preview-beam", type=int, default=d.PREVIEW_BEAM)
    p.add_argument("--prefix", action="store_true",
                   help="force each preview pass to start with the shown text")
    p.add_argument("--fallback", action="store_true",
                   help="preview with faster-whisper's sampled temperature fallback "
                        "(the pre-tune-2 decode) instead of temperature 0")
    p.add_argument("--preview-mode", default=None, choices=sorted(d.PREVIEW_MODES),
                   help="policy the replayed Session runs (default: the live default)")
    p.add_argument("--keymap", choices=(*d.SUPPORTED_KEYMAPS, "none"), default="us+intl",
                   help="typing-mode character set and folds to replay with "
                        "(default us+intl, this desktop; none = no typing guards)")
    p.add_argument("--final-model", default=d.DEFAULT_FINAL_MODEL)
    p.add_argument("--final-beam", type=int, default=None,
                   help="default: scribe serve's exact path (beam 5, WAV)")
    p.add_argument("--final-prompt", default=None, help="initial_prompt vocabulary")
    p.add_argument("--reference-model", default=None,
                   help="score finals by WER against this model (e.g. large-v3)")
    p.add_argument("--ticks", action="store_true", help="print per-tick rows")
    p.add_argument("--json", action="store_true", help="one JSON object per run")
    p.add_argument("--show-text", action="store_true",
                   help="print hypotheses to stderr (terminal only; private)")
    a = p.parse_args(argv)
    lang = None if a.language == "auto" else a.language
    exact = a.final_beam is None and a.final_prompt is None
    try:
        preview, final = _engines(a.preview_model, a.final_model, lang, a.preview_beam,
                                  a.prefix, a.final_beam or 5, a.final_prompt, exact,
                                  temp0=not a.fallback)
        policy = d._resolve_preview_mode(a.preview_mode)
        for clip in a.clips:
            pcm = read_clip(clip)
            ref = _reference(a.reference_model, pcm, lang) if a.reference_model else None
            for run in range(a.runs):
                show = (lambda m: print(m, file=sys.stderr)) if a.show_text else None
                rep = simulate(pcm, preview, final, a.interval, show, policy=policy,
                               keymap=None if a.keymap == "none" else a.keymap)
                out = {
                    "clip": clip.name, "run": run, "clip_s": round(rep.clip_s, 1),
                    "passes": sum(t.ran for t in rep.ticks),
                    "dropped": sum(t.dropped for t in rep.ticks),
                    "max_pass_s": round(max((t.pass_s for t in rep.ticks), default=0), 2),
                    "mean_pass_s": round(sum(t.pass_s for t in rep.ticks if t.ran)
                                         / max(1, sum(t.ran for t in rep.ticks)), 2),
                    "final_latency_s": round(rep.final_latency, 2),
                    "final_typing_s": round(rep.final_typing_s, 2),
                    "final_words": len(words(rep.final)),
                    "final_digest": d.text_digest(rep.final),
                    "first_typed_s": None if rep.first_typed_t is None
                    else round(rep.first_typed_t, 2),
                    "live": {"shown_at_release": rep.shown_at_release,
                             "shown_chars_at_release": rep.shown_chars_at_release,
                             "preview_back": rep.preview_back,
                             "preview_typed": rep.preview_typed,
                             "final_back": rep.final_back, "final_typed": rep.final_typed},
                    "policies": {n: score_policy(rep, pol) for n, pol in POLICIES.items()},
                }
                if ref is not None:
                    errs, n = word_errors(ref, rep.final)
                    out["final_wer_vs_ref"] = round(errs / n, 3) if n else None
                if a.ticks:
                    out["ticks"] = tick_rows(rep)
                if a.json:
                    print(json.dumps(out))
                else:
                    _print_human(out)
    except (ReplayError, d.DictateError) as e:
        sys.exit(str(e))


def _print_human(out: dict) -> None:
    print(f"{out['clip']} run={out['run']} clip={out['clip_s']}s passes={out['passes']} "
          f"mean_pass={out['mean_pass_s']}s max_pass={out['max_pass_s']}s "
          f"final_latency={out['final_latency_s']}s final_typing={out['final_typing_s']}s "
          f"final_words={out['final_words']} "
          f"digest={out['final_digest']} dropped={out['dropped']} "
          f"live_shown@release={out['live']['shown_at_release']} "
          f"live_preview_back={out['live']['preview_back']} "
          f"live_final_back={out['live']['final_back']}"
          + (f" wer={out['final_wer_vs_ref']}" if "final_wer_vs_ref" in out else ""))
    for t in out.get("ticks", []):
        print(f"  t={t['t']:5.1f} audio={t['audio_s']:5.1f} pass={t['pass_s']:.2f} "
              f"ran={int(t['ran'])} hyp={t['hyp_words']:3d} shown={t['shown_words']:3d} "
              f"diff_prev={t['first_diff']} diff_shown={t['shown_diff']} "
              f"zratio={t['zratio']} dropped={int(t['dropped'])}")
    for name, s in out["policies"].items():
        print(f"  {name:10s} first_word={s['first_word_s']}s shown@release="
              f"{s['shown_at_release']}/{s['final_words']} freeze={s['longest_freeze_s']}s "
              f"backlog={s['mean_backlog_words']} preview_back={s['preview_backspaces']} "
              f"rewrites={s['rewrite_ticks']}/{s['passes']} final_back={s['final_backspaces']} "
              f"shown_wer={s['shown_wer_vs_final']}")


if __name__ == "__main__":
    main()
