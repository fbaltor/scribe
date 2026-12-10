"""Tests for scribe.dictate -- stdlib unittest, engines and devices mocked at the seams."""
from __future__ import annotations

import hashlib
import io
import os
import struct
import threading
import unittest
import wave
from unittest import mock

from scribe import dictate as d

SPEECH = struct.pack("<h", 8000) * (d.RATE * 2)   # 2 s, RMS ~0.24
SILENCE = b"\x00\x00" * (d.RATE * 2)              # 2 s


class RewriteOps(unittest.TestCase):
    def test_append_only(self):
        self.assertEqual(d.rewrite_ops("I want", "I want to"), (0, " to"))

    def test_mid_word_correction(self):
        self.assertEqual(d.rewrite_ops("I want to rite", "I want to write the"),
                         (4, "write the"))

    def test_full_replace(self):
        self.assertEqual(d.rewrite_ops("hello", "Yellow."), (5, "Yellow."))

    def test_empty_target_erases_only_what_was_typed(self):
        self.assertEqual(d.rewrite_ops("abc", ""), (3, ""))

    def test_accents_count_as_one_char(self):
        self.assertEqual(d.rewrite_ops("ação", "ação é"), (0, " é"))
        self.assertEqual(d.rewrite_ops("açao", "ação"), (2, "ão"))

    def test_backspaces_never_exceed_shown(self):
        for shown, target in [("", "x"), ("ab", "zzzz"), ("çã", ""), ("same", "same")]:
            back, _ = d.rewrite_ops(shown, target)
            self.assertLessEqual(back, len(shown))


class RevisePreview(unittest.TestCase):
    """tune-2: live rewrite (spec amendment 2026-12-09) -- latest pass, holdback 1."""

    def test_latest_pass_minus_last_word(self):
        self.assertEqual(d.revise_preview("", "", "we go to the"), "we go to")
        self.assertEqual(d.revise_preview("", "", "hello"), "")
        self.assertEqual(d.revise_preview("", "", ""), "")

    def test_appends_at_once(self):
        self.assertEqual(d.revise_preview("we go", "we go to", "we go to the shop"),
                         "we go to the")

    def test_confirmed_revision_rewrites_shown_words(self):
        # two passes agree on the new reading of a shown word: rewrite it
        self.assertEqual(d.revise_preview("we go to", "we went to the x", "we went to the shop"),
                         "we went to the")

    def test_session_rewrites_the_differing_suffix(self):
        ops: list = []
        hyps = iter(["we go to the", "we went to the shop", "we went to the shop now"])
        s = d.Session(lambda _p: next(hyps), lambda _p: "", lambda b, t: ops.append((b, t)) or True,
                      60, policy=d.revise_preview)
        s.stats = {"previews": 0, "skipped": 0, "max_pass": 0.0, "dropped": 0}
        s.feed(SPEECH * 3)
        s.tick()                      # shows "we go to"
        s.tick()                      # unconfirmed revision: append-free hold
        s.tick()                      # confirmed: rewrite "go to" -> "went to the shop"
        self.assertEqual(s.shown, "we went to the shop")
        self.assertEqual(sum(b for b, _t in ops), len("go to"))

    def test_backspaces_never_exceed_typed_under_revision(self):
        import random
        rng = random.Random(7)
        vocab = ["a", "bb", "ccc", "\u00e7\u00e3o", "dd", "e"]
        for _ in range(200):
            ops: list = []
            hyps = [" ".join(rng.choice(vocab) for _ in range(rng.randint(0, 8)))
                    for _ in range(12)]
            s = d.Session(lambda _p: "", lambda _p: "",
                          lambda b, t, o=ops: o.append((b, t)) or True,
                          60, policy=d.revise_preview)
            prev = ""
            for h in hyps[:-1]:          # the tick's policy + rewrite path, minus audio
                s._apply(d.revise_preview(s.shown, prev, h), preview=True)
                prev = h
            s._apply(hyps[-1])           # final rewrite
            back = typed = 0
            for b, t in ops:             # running totals: never erase more than typed
                back += b
                typed += len(t)
                self.assertLessEqual(back, typed)
            self.assertEqual(s.shown, hyps[-1])

    def test_taint_still_stops_all_edits(self):
        ops: list = []
        hyps = iter(["one two three", "one too three four"] * 3)
        s = d.Session(lambda _p: next(hyps), lambda _p: "One two.",
                      lambda b, t: ops.append((b, t)) or True, 60, policy=d.revise_preview)
        s.stats = {"previews": 0, "skipped": 0, "max_pass": 0.0, "dropped": 0}
        s.feed(SPEECH)
        s.tick()
        n = len(ops)
        s.taint()
        s.tick()
        s.stop()
        self.assertEqual(len(ops), n)


class ReviseAlignment(unittest.TestCase):
    """tune-fix-1 T2 + lows: the frozen head is spliced by content, never by index."""

    def test_window_constant(self):
        self.assertEqual((d.REVISE_WINDOW, d.PREVIEW_HOLDBACK), (3, 1))

    def test_frozen_head_kept_when_the_pass_rewords_it(self):
        # > 3 shown words: the first ones are frozen even if the pass rewords them
        self.assertEqual(d.revise_preview("a b c d e", "", "X Y c d e f g"),
                         "a b c d e f")

    def test_inserted_word_before_the_head_is_not_duplicated(self):
        # opus F1: positional splice gave 'a b b c d e'
        self.assertEqual(d.revise_preview("a b c d e", "", "x a b c d e f"), "a b c d e")

    def test_merged_words_in_the_head_do_not_drop_a_word(self):
        # opus F1: positional splice gave 'all right so go now and' ("we" dropped)
        self.assertEqual(d.revise_preview("all right so we go now", "",
                                          "alright so we go now and then"),
                         "all right so we go now and")

    def test_codex_insertion_case(self):
        out = d.revise_preview("one two three four five six", "",
                               "new one two three four five six seven eight")
        self.assertEqual(out, "one two three four five six seven")

    def test_no_anchor_keeps_shown(self):
        self.assertEqual(d.revise_preview("a b c d e f", "", "p q r s t u v w"),
                         "a b c d e f")

    def test_two_unanchored_passes_resync_the_whole_preview(self):
        # the re-measure after T2 froze clips whose opening words tiny re-worded
        # (both anchors missed on every pass): a confirmed disagreement re-syncs
        self.assertEqual(d.revise_preview("a b c d e", "p q r s t u v", "p q r s t u v w"),
                         "p q r s t u v")
        # ...but never shrinks the preview
        self.assertEqual(d.revise_preview("a b c d e f g", "p q r", "p q r s"),
                         "a b c d e f g")
        # ...and only near the start: a re-sync erasing more than RESYNC_MAX_CHARS
        # would cost seconds of typing mid-speech (replay: ~5 s, no previews meanwhile)
        self.assertEqual(d.RESYNC_MAX_CHARS, 40)
        long_shown = " ".join(["word"] * 12)                # 59 chars, all erased
        new = " ".join(["other"] * 14)
        self.assertEqual(d.revise_preview(long_shown, new, new + " x"), long_shown)

    def test_far_anchor_is_rejected(self):
        # review round 2, R2-A (opus): a unique "we" at the start anchored a merge
        # ("we will" -> "well") 7 words early and duplicated a whole run
        shown = "we can go there now and then we will see it"
        out = d.revise_preview(shown, "", "we can go there now and then well see it clearly today")
        w = out.split()
        trigrams = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
        self.assertEqual(len(trigrams), len(set(trigrams)), out)   # no duplicated run
        self.assertLessEqual(len(w), len(shown.split()) + 2)
        self.assertTrue(out.startswith("we can go there now and then"))

    def test_window_anchor_inside_the_window(self):
        # the frozen end and the window's first word are both reworded: the window's
        # later words still anchor the join
        self.assertEqual(d.revise_preview("one two three four five six seven eight", "",
                                          "one two three four fiver sics seven eight nine ten"),
                         "one two three four five sics seven eight nine")

    def test_slid_pass_needs_a_multi_word_anchor(self):
        # past 29 s the expected position is unknown: one shared word is not enough
        shown = " ".join(f"w{i}" for i in range(60))
        hyp = " ".join([f"w{i}" for i in range(40, 55)] + ["X", "w56", "q", "r", "s", "t"])
        self.assertEqual(d.revise_preview(shown, "", hyp, slid=True), shown)   # slid (N1)

    def test_slide_detected_from_audio_keeps_growing(self):
        # review round 3, N1 (glm minimal repro): just past 29 s the pass is about as
        # long as the frozen head, so a word-count test missed the slide and the
        # distance bound froze the preview
        shown = " ".join(f"w{i}" for i in range(57))
        hyp = " ".join(f"w{i}" for i in range(4, 60))
        self.assertEqual(d.revise_preview(shown, "", hyp, slid=True),
                         " ".join(f"w{i}" for i in range(59)))
        # without the audio signal the R2-A bound still refuses the far join
        self.assertEqual(d.revise_preview(shown, "", hyp), shown)

    def test_slid_far_anchor_still_rejected(self):
        # contract change (tune-fix-4, M1): a pass bringing > PREVIEW_MAX_NEW_WORDS new
        # words after a slide is no longer refused -- its unique 3-word frozen-head
        # anchor joins it (this used to freeze the preview until release)
        shown = " ".join(f"w{i}" for i in range(60))
        hyp = " ".join([f"w{i}" for i in range(40, 57)] + [f"n{i}" for i in range(16)])
        self.assertEqual(d.revise_preview(shown, "", hyp, slid=True),
                         " ".join([f"w{i}" for i in range(57)] + [f"n{i}" for i in range(15)]))
        self.assertEqual(d.PREVIEW_MAX_NEW_WORDS, 10)

    def test_slid_retry_refuses_an_ambiguous_anchor(self):
        # R2-A protection in the M1 retry: a frozen-head phrase that occurs twice in
        # the pass (or earlier in the head) cannot anchor a far join
        frozen = [f"w{i}" for i in range(54)] + ["and", "then", "we"]
        shown = " ".join(frozen + ["x", "y", "z"])
        hyp = " ".join(["and", "then", "we"] + [f"n{i}" for i in range(14)]
                       + ["and", "then", "we"] + [f"m{i}" for i in range(16)])
        self.assertEqual(d.revise_preview(shown, "", hyp, slid=True), shown)

    def test_m1_big_gaps_after_a_slide_keep_growing(self):
        # review round 4, M1 (opus): 12 new words per pass after a slide froze at 57
        spoken = 57
        shown = " ".join(f"w{i}" for i in range(spoken))
        prev = ""
        for _ in range(4):
            spoken += 12
            hyp = " ".join(f"w{i}" for i in range(spoken - 58, spoken))
            shown = d.revise_preview(shown, prev, hyp, slid=True)
            prev = hyp
        self.assertEqual(len(shown.split()), spoken - 1)

    def test_r2a_cases_hold_when_slid(self):
        shown = "we can go there now and then we will see it"
        out = d.revise_preview(shown, "", "we can go there now and then well see it clearly today",
                               slid=True)
        w = out.split()
        self.assertEqual(len(set(zip(w, w[1:], w[2:]))), len(w) - 2, out)

    def test_anchor_distance_bound(self):
        # a hit farther than REVISE_WINDOW from the expected position is no anchor
        self.assertIsNone(d._find_anchor(["x", "a", "b", "c", "d", "e", "f", "g", "h"],
                                         ["a"], expected=8, at_end=True))
        self.assertEqual(d._find_anchor(["x", "a", "b", "c", "d", "e", "f", "g", "h"],
                                        ["f"], expected=8, at_end=True), 7)

    def test_empty_or_short_pass_never_erases(self):
        for shown, hyp in [("a b c", ""), ("a b c", "x"), ("a b c d", "x y"),
                           ("a b c d e", "a b x")]:
            self.assertEqual(d.revise_preview(shown, "", hyp), shown, (shown, hyp))

    def test_window_slide_past_29s_keeps_growing(self):
        # fable F5: after the window slides, the pass starts k words later
        shown = " ".join(f"w{i}" for i in range(60))
        hyp = " ".join(f"w{i}" for i in range(20, 65))
        # contract change (N1): the slide is signalled from the audio, not inferred
        # from word counts
        self.assertEqual(d.revise_preview(shown, "", hyp, slid=True),
                         " ".join(f"w{i}" for i in range(64)))

    def test_repeated_anchor_word_picks_the_expected_position(self):
        # single-word anchors are only used when unique
        self.assertEqual(d.revise_preview("so we so we go", "", "and so we so we go on"),
                         "so we so we go")


class LongUtterance(unittest.TestCase):
    """N1 at Session level (glm probe): steady speech past the 29 s window."""

    def test_preview_keeps_growing_past_29s(self):
        rate, step = 2.0, 1.4                      # words/s, seconds of audio per tick
        fed = {"b": 0}

        def preview(window):
            end_s = fed["b"] / d.BYTES_PER_SEC
            start_s = end_s - len(window) / d.BYTES_PER_SEC
            return " ".join(f"w{i}" for i in range(int(start_s * rate), int(end_s * rate)))

        s = d.Session(preview, lambda _p: "", lambda b, t: True, 60)
        s.stats = {"previews": 0, "skipped": 0, "max_pass": 0.0, "dropped": 0}
        chunk = struct.pack("<h", 8000) * int(step * d.RATE)
        shown_at: dict = {}
        t = 0.0
        while t < 45.0:
            s.feed(chunk)
            fed["b"] += len(chunk)
            t += step
            s.tick()
            shown_at[round(t, 1)] = len(s.shown.split())
        after_31 = [n for tt, n in shown_at.items() if tt > 31]
        self.assertGreater(after_31[-1], after_31[0] + 15)       # still growing
        self.assertGreaterEqual(after_31[-1], int(44 * rate) - 4)


class AudioDuringPass(unittest.TestCase):
    """H1 (review round 4): live, the capture thread feeds audio while the preview
    engine runs; the slide flag must come from the snapshot the window was cut from."""

    def _run(self, until_s, rate=2.0, step=1.4, during=0.6, stall_at=None, stall_s=0.0):
        """Steady speech; each pass feeds `during` s of audio while it runs."""
        chunk = struct.pack("<h", 8000)
        fed = {"b": 0}
        s: d.Session

        def feed(seconds):
            n = int(seconds * d.RATE)
            s.feed(chunk * n)
            fed["b"] += n * 2

        def preview(window):
            end_s = fed["b"] / d.BYTES_PER_SEC
            start_s = end_s - len(window) / d.BYTES_PER_SEC
            # hashed words: "w100 w101 ..." compresses past the runaway ratio at length
            text = " ".join(hashlib.md5(str(i).encode()).hexdigest()[:6]
                            for i in range(int(start_s * rate), int(end_s * rate)))
            feed(during)                       # capture keeps running during inference
            return text

        s = d.Session(preview, lambda _p: "", lambda b, t: True, 60)
        s.stats = {"previews": 0, "skipped": 0, "max_pass": 0.0, "dropped": 0}
        shown_at: list = []
        while fed["b"] / d.BYTES_PER_SEC < until_s:
            gap = step - during
            if stall_at is not None and abs(fed["b"] / d.BYTES_PER_SEC - stall_at) < step / 2:
                gap += stall_s                 # one slow tick (load, long typing)
            feed(gap)
            s.tick()
            shown_at.append((fed["b"] / d.BYTES_PER_SEC, len(s.shown.split())))
        return shown_at

    def test_below_29s_the_preview_grows(self):
        shown_at = self._run(20.0)
        self.assertGreaterEqual(shown_at[-1][1], int(18 * 2.0))

    def test_above_29s_the_preview_keeps_growing(self):
        shown_at = self._run(45.0)
        after = [n for t, n in shown_at if t > 31]
        self.assertGreater(after[-1], after[0] + 15)
        self.assertGreaterEqual(after[-1], int(43 * 2.0))

    def test_a_stall_after_the_slide_does_not_freeze(self):
        # review round 4, M1 (fable): one ~4 s stall at 33 s froze it until release
        shown_at = self._run(48.0, rate=3.0, stall_at=33.0, stall_s=4.0)
        after = [n for t, n in shown_at if t > 40]
        self.assertGreater(after[-1], after[0] + 10)


class UntypablePreviewWords(unittest.TestCase):
    """tune-fix-1 (opus F6): one untypable word no longer freezes the preview."""

    def test_untypable_word_hidden_rest_shown(self):
        logs: list = []
        s = d.Session(lambda _p: "", lambda _p: "", lambda b, t: True, 60, log=logs.append,
                      typable=d.typable_chars("us"))
        s._apply("we went to the caf\u00e9 and sat", preview=True)
        self.assertEqual(s.shown, "we went to the and sat")
        self.assertFalse(s.tainted)
        self.assertTrue(any("untypable" in m for m in logs))
        self.assertFalse(any("caf" in m for m in logs))


class NoSpeechSkip(unittest.TestCase):
    """tune-fix-1 (opus F5): faster-whisper's no-speech skip is reapplied by hand,
    because log_prob_threshold=None (no low-logprob fallback) would change it."""

    def test_preview_drops_no_speech_segments_like_faster_whisper(self):
        import sys

        class Seg:
            def __init__(self, text, nsp, lp):
                self.text, self.no_speech_prob, self.avg_logprob = text, nsp, lp

        calls: list = []

        class Model:
            def transcribe(self, *_a, **kw):
                calls.append(kw)
                return iter([Seg(" keep ", 0.1, -0.3), Seg(" silence ", 0.9, -1.5),
                             Seg(" confident ", 0.9, -0.5), Seg(" edge ", 0.61, -1.0)]), None

        with mock.patch.dict(sys.modules, {"numpy": mock.MagicMock()}), \
                mock.patch("scribe.transcribe._load_model", return_value=Model()):
            run = d._preview_engine("tiny", "en")
            out = run(b"\0\0" * 10)
        self.assertEqual(out, "keep confident")
        kw = calls[-1]
        self.assertIsNone(kw["no_speech_threshold"])
        self.assertIsNone(kw["log_prob_threshold"])
        self.assertEqual((d.NO_SPEECH_THRESHOLD, d.LOG_PROB_THRESHOLD), (0.6, -1.0))


class TickRunawayWindow(unittest.TestCase):
    """The runaway rate is measured against the window's own length."""

    def test_rate_uses_window_seconds(self):
        import hashlib
        hyp = " ".join(hashlib.sha256(bytes([i])).hexdigest()[:6] for i in range(50))
        self.assertLess(d.compression_ratio(hyp), d.MAX_COMPRESSION_RATIO)  # rate, not ratio
        s = d.Session(lambda _p: hyp, lambda _p: "", lambda b, t: True, 60)
        s.stats = {"previews": 0, "skipped": 0, "max_pass": 0.0, "dropped": 0}
        s.feed(SPEECH * 5)                                  # 10 s: 5 words/s
        s.tick()
        self.assertEqual(s.stats["dropped"], 1)


class CliWiring(unittest.TestCase):
    """--preview-mode reaches dictate(); dictate() hands the policy on."""

    def test_cmd_dictate_passes_modes(self):
        import argparse

        from scribe import __main__ as m
        args = argparse.Namespace(dry_run=True, preview_model=None, final_model=None, key=None,
                                  language=None, interval=None, save_clips=None,
                                  preview_mode="calm")
        with mock.patch.object(m.dictate_mod, "dictate") as dic:
            m.cmd_dictate(args)
        self.assertEqual(dic.call_args.kwargs["preview_mode"], "calm")

    def test_dictate_hands_the_policy_to_sessions(self):
        holder: dict = {}
        run_dictate(lambda down, up, other: (down(), up()), lambda _p: "Final.",
                    holder=holder, preview_mode="calm")
        self.assertIs(holder["session_cls"].call_args.kwargs["policy"], d.next_preview)


class RunawayGuard(unittest.TestCase):
    """tune-2: a pass with more than MAX_PREVIEW_WPS words per second is dropped."""

    def test_is_runaway(self):
        self.assertEqual(d.MAX_PREVIEW_WPS, 4.5)
        self.assertTrue(d.is_runaway("w " * 10, 2.0))      # 5 words/s
        self.assertFalse(d.is_runaway("w " * 9, 2.0))      # 4.5 words/s
        self.assertFalse(d.is_runaway("", 0.0))

    def test_repetition_loop_under_the_rate_limit_is_runaway(self):
        # clip B (tune-2): an 85-word loop in 21 s (4.05 words/s) had zlib ratio 5.75;
        # normal passes stayed <= 1.62
        loop = "and then we went to the place " * 12            # 84 words
        self.assertFalse(len(loop.split()) > d.MAX_PREVIEW_WPS * 21.0)
        self.assertGreater(d.compression_ratio(loop), d.MAX_COMPRESSION_RATIO)
        self.assertTrue(d.is_runaway(loop, 21.0))
        self.assertEqual(d.MAX_COMPRESSION_RATIO, 2.4)
        speech = ("so the idea is to test whether the preview keeps up while I talk about "
                  "several different things in one long sentence")
        self.assertLess(d.compression_ratio(speech), d.MAX_COMPRESSION_RATIO)
        self.assertFalse(d.is_runaway(speech, 8.0))
        self.assertEqual(d.compression_ratio(""), 0.0)

    def test_known_false_positive_genuine_repetition(self):
        # stated trade-off (fable F6): emphatic repetition reads as a loop and the
        # pass is dropped; the preview waits for a longer pass, the final is unaffected
        self.assertTrue(d.is_runaway("very " * 10 + "good", 10.0))
        self.assertFalse(d.is_runaway(" ".join(str(i) for i in range(1, 21)), 10.0))

    def test_runaway_pass_dropped_without_output(self):
        ops: list = []
        logs: list = []
        hyps = iter(["ok then", "loop " * 40])
        s = d.Session(lambda _p: next(hyps), lambda _p: "", lambda b, t: ops.append((b, t)) or True,
                      60, log=logs.append, policy=d.revise_preview)
        s.stats = {"previews": 0, "skipped": 0, "max_pass": 0.0, "dropped": 0}
        s.feed(SPEECH)                 # 2 s window: 40 words is runaway
        s.tick()
        shown = s.shown
        s.tick()
        self.assertEqual(s.shown, shown)
        self.assertEqual(s.stats["dropped"], 1)
        self.assertEqual(s._prev_hyp, "ok then")          # dropped pass not remembered
        self.assertTrue(any("runaway" in m for m in logs))
        self.assertFalse(any("loop" in m for m in logs))


class PreviewDecode(unittest.TestCase):
    """tune-2: preview passes decode at temperature 0; the one fallback (0.5) is
    triggered only by the repetition signal, never by low log-probability."""

    def test_temperature_zero_with_loop_only_fallback(self):
        import sys
        calls: list = []

        class Model:
            def transcribe(self, *_a, **kw):
                calls.append(kw)
                return iter([]), None

        fake_np = mock.MagicMock()
        with mock.patch.dict(sys.modules, {"numpy": fake_np}), \
                mock.patch("scribe.transcribe._load_model", return_value=Model()):
            run = d._preview_engine("tiny", "en")
            run(b"\0\0" * 10)
        warm, *passes = calls
        self.assertEqual(warm.get("temperature"), 0.0)
        self.assertTrue(passes)
        for kw in passes:
            self.assertEqual(list(kw["temperature"]), [0.0, 0.5])
            self.assertIn("log_prob_threshold", kw)
            self.assertIsNone(kw["log_prob_threshold"])


class PreviewMode(unittest.TestCase):
    def test_resolver(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIs(d._resolve_preview_mode(None), d.revise_preview)
            self.assertIs(d._resolve_preview_mode("calm"), d.next_preview)
        with mock.patch.dict(os.environ, {"SCRIBE_DICTATE_PREVIEW_MODE": "calm"}):
            self.assertIs(d._resolve_preview_mode(None), d.next_preview)
            self.assertIs(d._resolve_preview_mode("revise"), d.revise_preview)
        with mock.patch.dict(os.environ, {"SCRIBE_DICTATE_PREVIEW_MODE": ""}):
            self.assertIs(d._resolve_preview_mode(None), d.revise_preview)
        with self.assertRaises(d.DictateError):
            d._resolve_preview_mode("wild")

    def test_session_default_is_revise(self):
        s = d.Session(lambda _p: "", lambda _p: "", lambda b, t: True, 60)
        self.assertIs(s._policy, d.revise_preview)


class CalmPreview(unittest.TestCase):
    def test_grows_only_by_words_stable_across_two_passes(self):
        self.assertEqual(d.next_preview("", "I want to", "I want two"), "I want")

    def test_first_pass_shows_nothing(self):
        self.assertEqual(d.next_preview("", "", "hello there"), "")

    def test_never_changes_shown_words_while_speaking(self):
        # passes now agree on a different second word: keep what is shown
        self.assertEqual(d.next_preview("I want", "I wanted it", "I wanted it"), "I want")

    def test_case_and_punctuation_flips_do_not_stall(self):
        # shown words keep their spelling; new stable words use the latest pass
        self.assertEqual(d.next_preview("so I", "so I want to", "So, I want two"),
                         "so I want")

    def test_never_shrinks(self):
        self.assertEqual(d.next_preview("I want to", "I", "I"), "I want to")


class Helpers(unittest.TestCase):
    def test_rms(self):
        self.assertEqual(d.pcm_rms(SILENCE), 0.0)
        self.assertAlmostEqual(d.pcm_rms(SPEECH), 8000 / 32768, places=4)
        self.assertEqual(d.pcm_rms(b""), 0.0)

    def test_wav_bytes_roundtrip(self):
        with wave.open(io.BytesIO(d.wav_bytes(SPEECH))) as w:
            self.assertEqual((w.getnchannels(), w.getsampwidth(), w.getframerate()),
                             (1, 2, d.RATE))
            self.assertEqual(w.readframes(w.getnframes()), SPEECH)

    def test_digest_hides_text(self):
        self.assertEqual(len(d.text_digest("secret words")), 12)
        self.assertNotIn("secret", d.text_digest("secret words"))


class Resolvers(unittest.TestCase):
    def test_flag_beats_env_beats_default(self):
        with mock.patch.dict(os.environ, {"SCRIBE_DICTATE_KEY": "PAUSE"}):
            self.assertEqual(d._resolve_key("SCROLLLOCK"), 70)
            self.assertEqual(d._resolve_key(None), 119)
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(d._resolve_key(None), 119)

    def test_f8_is_a_trigger(self):
        # F8 is a real, holdable key on the XPS (with Fn-lock); Fn+B Pause is a
        # firmware pulse (down/up 0.3 ms apart) and cannot be held.
        self.assertEqual(d._resolve_key("F8"), 66)

    def test_empty_env_counts_as_unset(self):
        env = {"SCRIBE_DICTATE_KEY": "", "SCRIBE_DICTATE_INTERVAL": "",
               "SCRIBE_DICTATE_LANGUAGE": "", "SCRIBE_DICTATE_PREVIEW_MODEL": ""}
        with mock.patch.dict(os.environ, env):
            self.assertEqual(d._resolve_key(None), 119)
            self.assertEqual(d._resolve_interval(None), d.DEFAULT_INTERVAL)
            self.assertEqual(d._resolve_language(None), "en")
            self.assertEqual(d._resolve_str(None, "SCRIBE_DICTATE_PREVIEW_MODEL", "tiny"), "tiny")

    def test_language_auto_means_detect(self):
        self.assertIsNone(d._resolve_language("auto"))

    def test_bad_values(self):
        with self.assertRaises(d.DictateError):
            d._resolve_key("NOPE")
        with self.assertRaises(d.DictateError):
            d._resolve_interval(0)
        with mock.patch.dict(os.environ, {"SCRIBE_DICTATE_INTERVAL": "fast"}), \
                self.assertRaises(d.DictateError):
            d._resolve_interval(None)


BITMAP = ("2000000000000000 0 40000 0 0 0 0 11100f02902007 f780307cfb10f001 "
          "feffffdfffcfffff fffffffffffffffe")

DEVICES = f"""\
I: Bus=0011 Vendor=0001 Product=0001 Version=ab83
N: Name="AT Translated Set 2 keyboard"
S: Sysfs=/devices/platform/i8042/serio0/input/input0
H: Handlers=sysrq kbd leds event0
B: KEY={BITMAP}

I: Bus=0003 Vendor=0000 Product=0000 Version=0000
N: Name="dotool keyboard"
S: Sysfs=/devices/virtual/input/input30
H: Handlers=sysrq kbd event15
B: KEY=ffffffffffffffff ffffffffffffffff

I: Bus=0019 Vendor=0000 Product=0001 Version=0000
N: Name="Power Button"
S: Sysfs=/devices/LNXSYSTM:00/input/input3
H: Handlers=kbd event3
B: KEY=10000000000000 0
"""


class Devices(unittest.TestCase):
    def test_key_bitmap(self):
        bitmap = BITMAP
        self.assertTrue(d._has_key(bitmap, 97))    # RIGHTCTRL
        self.assertTrue(d._has_key(bitmap, 1))     # ESC
        self.assertFalse(d._has_key(bitmap, 0))    # KEY_RESERVED
        self.assertFalse(d._has_key("0", 97))      # bitmap too short

    def test_find_keyboards_skips_virtual_and_keyless(self):
        self.assertEqual(d.find_keyboards(97, DEVICES), ["/dev/input/event0"])

    def test_parse_events(self):
        raw = d._EVENT.pack(1, 2, d.EV_KEY, 97, 1) + d._EVENT.pack(1, 3, 0, 0, 0)
        self.assertEqual(d.parse_events(raw), [(d.EV_KEY, 97, 1), (0, 0, 0)])


class SessionFlow(unittest.TestCase):
    def _session(self, preview, final=lambda pcm: "final text"):
        ops: list[tuple[int, str]] = []
        # calm pinned: the default became revise in tune-2 (these tests are calm's)
        s = d.Session(preview, final, lambda b, t: ops.append((b, t)) or True, interval=60,
                      policy=d.next_preview)
        s.stats = {"previews": 0, "skipped": 0, "max_pass": 0.0}
        return s, ops

    def test_silence_skips_the_engine(self):
        preview = mock.Mock(return_value="x")
        s, ops = self._session(preview)
        s.feed(SILENCE)
        s.tick()
        preview.assert_not_called()
        self.assertEqual((s.stats["skipped"], ops), (1, []))

    def test_too_little_audio_skips_the_engine(self):
        preview = mock.Mock(return_value="x")
        s, _ = self._session(preview)
        s.feed(SPEECH[: d.BYTES_PER_SEC // 2])
        s.tick()
        preview.assert_not_called()

    def test_preview_then_final_rewrite(self):
        hyps = iter(["hello wor", "hello world foo"])
        s, ops = self._session(lambda pcm: next(hyps), final=lambda pcm: "Hello world.")
        s.feed(SPEECH)
        s.tick()
        s.tick()
        self.assertEqual(s.shown, "hello")
        s._stop.set()
        self.assertEqual(s.stop(), "Hello world.")
        # contract change (fix-1 #2): ops go out in word-sized chunks;
        # (fix-2 R2-1a): backspace runs of at most 4
        self.assertEqual(ops, [(0, "hello"), (4, ""), (1, ""), (0, "Hello"), (0, " world.")])
        self.assertEqual(s.stats["words"], 2)

    def test_capture_cap(self):
        s, _ = self._session(lambda pcm: "")
        for _ in range(40):
            s.feed(SPEECH)
        self.assertEqual(len(s._snapshot()), int(d.MAX_CAPTURE_S * d.BYTES_PER_SEC))

    def test_release_waits_for_inflight_preview_before_final(self):
        order: list[str] = []
        entered, release_pass = threading.Event(), threading.Event()

        def preview(pcm):
            order.append("preview-start")
            entered.set()
            release_pass.wait(5)
            order.append("preview-end")
            return "late words here"

        def final(pcm):
            order.append("final")
            return "done"

        ops: list[tuple[int, str]] = []
        s = d.Session(preview, final, lambda b, t: ops.append((b, t)) or True, interval=0.01)
        s.feed(SPEECH)
        s.start()
        self.assertTrue(entered.wait(5))
        stopper = threading.Thread(target=s.stop)
        stopper.start()
        release_pass.set()
        stopper.join(5)
        self.assertEqual(order, ["preview-start", "preview-end", "final"])
        # the in-flight pass finished after release: its result is discarded
        self.assertEqual(ops, [(0, "done")])


class Taint(unittest.TestCase):
    def test_taint_stops_preview_and_final_rewrite(self):
        hyps = iter(["one two", "one two three"])
        ops: list[tuple[int, str]] = []
        preview = mock.Mock(side_effect=lambda pcm: next(hyps))
        s = d.Session(preview, lambda pcm: "One, two.", lambda b, t: ops.append((b, t)) or True,
                      interval=60)
        s.stats = {"previews": 0, "skipped": 0, "max_pass": 0.0}
        s.feed(SPEECH)
        s.tick()
        s.tick()
        self.assertEqual(ops, [(0, "one"), (0, " two")])   # chunked (fix-1 #2)
        s.taint()
        s.tick()
        self.assertEqual(preview.call_count, 2)          # no pass after taint
        self.assertEqual(s.stop(), "One, two.")         # final still computed (stats)
        self.assertEqual(ops, [(0, "one"), (0, " two")])  # ...but never typed
        self.assertTrue(s.stats["tainted"])


class KeyDispatch(unittest.TestCase):
    def _run(self, events, code=119):
        calls: list = []
        for etype, ecode, value in events:
            d.dispatch_key(etype, ecode, value, code,
                           lambda: calls.append("down"), lambda: calls.append("up"),
                           lambda c: calls.append(("other", c)))
        return calls

    def test_trigger_down_up_and_repeat_ignored(self):
        self.assertEqual(self._run([(d.EV_KEY, 119, 1), (d.EV_KEY, 119, 2),
                                    (d.EV_KEY, 119, 0)]), ["down", "up"])

    def test_other_keys_but_not_modifiers_or_releases(self):
        self.assertEqual(self._run([(d.EV_KEY, 30, 1), (d.EV_KEY, 30, 0), (d.EV_KEY, 42, 1),
                                    (d.EV_KEY, 97, 1), (0, 0, 0)]), [("other", 30)])


class KeyState(unittest.TestCase):
    def test_eviocgkey_number(self):
        # _IOC(_IOC_READ, 'E', 0x18, 96) as computed by <linux/input.h>
        self.assertEqual(d._eviocgkey(96), 0x80604518)

    def test_bits_set(self):
        buf = bytearray(96)
        buf[97 // 8] |= 1 << (97 % 8)
        buf[0] |= 1 << 1
        self.assertEqual(d.bits_set(bytes(buf)), {1, 97})

    def test_gate_waits_then_passes(self):
        states = iter([True, True, False])
        sleeps: list[float] = []
        self.assertTrue(d.wait_modifiers_clear(lambda: next(states), sleep=sleeps.append))
        self.assertEqual(len(sleeps), 2)

    def test_gate_has_no_timeout(self):
        # contract change (fix-1 #6): replaces test_gate_gives_up -- the gate waits for
        # modifiers to clear however long that takes; only cancellation ends it early
        states = iter([True] * 5000 + [False])
        self.assertTrue(d.wait_modifiers_clear(lambda: next(states), sleep=lambda _s: None))

    def test_gate_cancelled_while_modifier_held(self):
        polls = iter(range(100))
        self.assertFalse(d.wait_modifiers_clear(lambda: True,
                                                cancelled=lambda: next(polls) >= 3,
                                                sleep=lambda _s: None))


class DotoolLines(unittest.TestCase):
    def test_backspaces_then_type(self):
        self.assertEqual(d.dotool_lines(2, " to"), ["key backspace backspace", "type  to"])

    def test_long_backspace_runs_are_chunked(self):
        lines = d.dotool_lines(d.BACKSPACES_PER_LINE + 3, "")
        self.assertEqual([ln.count("backspace") for ln in lines], [d.BACKSPACES_PER_LINE, 3])

    def test_newlines_never_reach_dotool(self):
        self.assertEqual(d.dotool_lines(0, "a\nb"), ["type a b"])

    def test_noop(self):
        self.assertEqual(d.dotool_lines(0, ""), [])


class Entry(unittest.TestCase):
    def test_modifier_trigger_refused_without_grab(self):
        with self.assertRaises(d.DictateError):
            d.dictate(key="RIGHTCTRL")

    def test_missing_dotool(self):
        with mock.patch.dict(os.environ, {"SCRIBE_DICTATE_DOTOOL": ""}), \
                mock.patch.object(d.shutil, "which", return_value=None), \
                self.assertRaises(d.DictateError):
            d._resolve_dotool()

class UndeliveredOp(unittest.TestCase):
    def test_dropped_preview_op_taints_and_never_counts_as_shown(self):
        # the output gate gave up: nothing reached the app, so later backspaces
        # would erase text this session never typed
        hyps = iter(["one two", "one two three"])
        ops: list[tuple[int, str]] = []

        def sink(back, text):
            ops.append((back, text))
            return False

        s = d.Session(lambda pcm: next(hyps), lambda pcm: "One two three.", sink, interval=60)
        s.stats = {"previews": 0, "skipped": 0, "max_pass": 0.0}
        s.feed(SPEECH)
        s.tick()
        s.tick()
        self.assertEqual((ops, s.shown, s.tainted), ([(0, "one")], "", True))  # chunked
        s.stop()
        self.assertEqual(ops, [(0, "one")])


class TaintKeys(unittest.TestCase):
    def test_autorepeat_of_another_key_taints(self):
        calls: list = []
        d.dispatch_key(d.EV_KEY, 30, 2, 119, lambda: calls.append("down"),
                       lambda: calls.append("up"), lambda c: calls.append(("other", c)))
        self.assertEqual(calls, [("other", 30)])

    def test_held_trigger_is_not_a_modifier_for_the_gate(self):
        kb = object.__new__(d.Keyboards)
        with mock.patch.object(d.Keyboards, "keys_down", return_value={119}):
            self.assertFalse(kb.modifiers_down())
        with mock.patch.object(d.Keyboards, "keys_down", return_value={119, 29}):
            self.assertTrue(kb.modifiers_down())


class Sinks(unittest.TestCase):
    def test_dry_run_logs_counts_never_text(self):
        logs: list[str] = []
        sink = d.make_sink(None, logs.append)   # gate moved to the session (fix-1 #1)
        self.assertTrue(sink(2, "secret ç"))
        self.assertEqual(logs, ["  op back=2 type=8"])

    def test_typing_sends(self):
        # was test_typing_waits_for_gate_then_sends: the gate now lives in the session
        typer = mock.Mock()
        sink = d.make_sink(typer, lambda _m: None)
        self.assertTrue(sink(1, "x"))
        typer.send.assert_called_once_with(1, "x")

    # test_gate_timeout_drops_op_and_reports_it removed with the timeout itself
    # (fix-1 #6); its replacement is Gate.test_long_modifier_hold_still_types_final


def make_typer(env=None, stderr="", sleep=lambda _s: None, exit_code=None,
               stderr_stream=None, **kw):
    """A Typer over a mocked dotool process: (typer, proc, Popen mock).

    ``exit_code`` None = dotool stays alive through the startup check.
    """
    proc = mock.Mock()
    proc.stdin = io.StringIO()
    proc.stderr = io.StringIO(stderr) if stderr_stream is None else stderr_stream

    def wait(timeout=None):
        if exit_code is None and timeout is not None:
            raise d.subprocess.TimeoutExpired("dotool", timeout)
        return exit_code or 0

    proc.wait.side_effect = wait
    with mock.patch.dict(os.environ, env or {}, clear=True), \
            mock.patch.object(d.subprocess, "Popen", return_value=proc) as popen:
        t = d.Typer("/bin/dotool", sleep=sleep, **kw)
    return t, proc, popen


class TyperProcess(unittest.TestCase):
    def _typer(self, env=None, **kw):
        return make_typer(env, **kw)

    def test_send_writes_dotool_lines(self):
        t, proc, _ = self._typer()
        start = proc.stdin.getvalue()          # timing settings (fix-1 #2)
        t.send(2, " é")
        self.assertEqual(proc.stdin.getvalue()[len(start):],
                         "key backspace backspace\ntype  é\n")

    def test_layout_env_passes_through_and_keyboard_is_named(self):
        _t, _p, popen = self._typer({"DOTOOL_XKB_LAYOUT": "us", "DOTOOL_XKB_VARIANT": "intl"})
        env = popen.call_args.kwargs["env"]
        self.assertEqual((env["DOTOOL_XKB_LAYOUT"], env["DOTOOL_XKB_VARIANT"]), ("us", "intl"))
        self.assertEqual(env["DOTOOL_KEYBOARD_NAME"], d.DOTOOL_KEYBOARD_NAME)

    def test_dead_dotool_is_a_dictate_error(self):
        t, proc, _ = self._typer()
        proc.stdin = mock.Mock()
        proc.stdin.write.side_effect = BrokenPipeError
        with self.assertRaises(d.DictateError):
            t.send(0, "x")

    def test_keymap_description(self):
        self.assertIsNone(d.dotool_keymap({}))
        self.assertIsNone(d.dotool_keymap({"DOTOOL_XKB_LAYOUT": "", "XKB_DEFAULT_LAYOUT": ""}))
        self.assertEqual(d.dotool_keymap({"DOTOOL_XKB_LAYOUT": "us",
                                          "DOTOOL_XKB_VARIANT": "intl"}), "us+intl")
        self.assertEqual(d.dotool_keymap({"XKB_DEFAULT_LAYOUT": "br"}), "br")

    def test_dotool_path_from_env(self):
        with mock.patch.dict(os.environ, {"SCRIBE_DICTATE_DOTOOL": "/x/dotool"}):
            self.assertEqual(d._resolve_dotool(), "/x/dotool")

SLOW = 0.002   # gate poll used by the race tests below


class Gate(unittest.TestCase):
    """fix-1 #1/#5/#6: the modifier gate is cancellable and fails closed."""

    def test_taint_while_waiting_at_gate_sends_nothing(self):
        # reviewer probe TAINT_RACE: a gate that ignores cancellation and opens late
        entered, go = threading.Event(), threading.Event()

        def gate(cancelled):
            entered.set()
            go.wait(5)
            return True

        ops: list = []
        s = d.Session(lambda _p: "", lambda _p: "", lambda b, t: ops.append((b, t)) or True,
                      60, gate=gate)
        s.shown = "old"
        worker = threading.Thread(target=s._apply, args=("new",))
        worker.start()
        self.assertTrue(entered.wait(5))
        s.taint()
        go.set()
        worker.join(5)
        self.assertEqual(ops, [])

    def test_real_gate_returns_as_soon_as_session_is_tainted(self):
        ops: list = []
        s = d.Session(lambda _p: "", lambda _p: "", lambda b, t: ops.append((b, t)) or True,
                      60, gate=d.make_gate(lambda: True, threading.Event(), poll=SLOW))
        worker = threading.Thread(target=s._apply, args=("new",))
        worker.start()
        s.taint()
        worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(ops, [])

    def test_release_while_preview_waits_at_gate_sends_nothing(self):
        # reviewer probe RELEASE_RACE
        entered, go = threading.Event(), threading.Event()

        def gate(cancelled):
            entered.set()
            go.wait(5)
            return not cancelled()

        ops: list = []
        s = d.Session(lambda _p: "preview", lambda _p: "", lambda b, t: ops.append((b, t)) or True,
                      0.001, gate=gate, policy=d.next_preview)   # calm pinned (tune-2)
        s.feed(SPEECH)
        s._prev_hyp = "preview"
        s.start()
        self.assertTrue(entered.wait(5))
        s.release()
        go.set()
        assert s._ticker is not None
        s._ticker.join(5)
        self.assertEqual(ops, [])

    def test_long_modifier_hold_still_types_final(self):
        # fix-1 #6: no timeout -- a held Shift delays the final, never discards it
        held = iter([True] * 200 + [False] * 100)
        ops: list = []
        s = d.Session(lambda _p: "", lambda _p: "Done.", lambda b, t: ops.append((b, t)) or True,
                      60, gate=d.make_gate(lambda: next(held), threading.Event(), poll=0))
        s.feed(SPEECH)
        s.stop()
        self.assertEqual((ops, s.tainted), ([(0, "Done.")], False))

    def test_shutdown_cancels_the_gate(self):
        shutdown = threading.Event()
        shutdown.set()
        self.assertFalse(d.make_gate(lambda: True, shutdown, poll=0)(lambda: False))

    def test_unreadable_key_state_taints(self):
        # reviewer probe IOCTL_FAILURE: fail closed
        kb = object.__new__(d.Keyboards)
        kb.fds = [123]
        with mock.patch.object(d.fcntl, "ioctl", side_effect=OSError(19, "No such device")), \
                self.assertRaises(d.KeyStateError) as err:
            kb.modifiers_down()
        self.assertEqual(err.exception.errno, 19)

        logs: list[str] = []
        ops: list = []
        s = d.Session(lambda _p: "", lambda _p: "", lambda b, t: ops.append((b, t)) or True,
                      60, log=logs.append,
                      gate=d.make_gate(kb.modifiers_down, threading.Event(), poll=0))
        with mock.patch.object(d.fcntl, "ioctl", side_effect=OSError(19, "No such device")):
            s._apply("secret words")
        self.assertEqual((ops, s.tainted, s.shown), ([], True, ""))
        self.assertTrue(any("errno=19" in m for m in logs))
        self.assertFalse(any("secret" in m for m in logs))


class Chunks(unittest.TestCase):
    """fix-1 #2: word-sized chunks, gate/taint/stop re-checked between them."""

    def test_plan_chunks(self):
        self.assertEqual(d.plan_chunks(0, "Hello world."), [(0, "Hello"), (0, " world.")])
        self.assertEqual(d.plan_chunks(3, " to"), [(3, ""), (0, " to")])
        self.assertEqual(d.plan_chunks(0, "a "), [(0, "a"), (0, " ")])
        self.assertEqual(d.plan_chunks(0, ""), [])

    def test_long_runs_are_split(self):
        # contract change (fix-2 R2-1a): text chunks <= CHUNK_CHARS (8), backspace
        # runs <= BACK_CHUNK (4) -- they used to share one 16-char limit
        word = "x" * (d.CHUNK_CHARS * 2 + 1)
        self.assertEqual([len(t) for _b, t in d.plan_chunks(0, word)],
                         [d.CHUNK_CHARS, d.CHUNK_CHARS, 1])
        self.assertEqual([b for b, _t in d.plan_chunks(d.BACK_CHUNK + 2, "")],
                         [d.BACK_CHUNK, 2])

    def test_chunk_limits(self):
        # fix-2 R2-1a: at most 8 keystrokes in flight
        self.assertEqual((d.CHUNK_CHARS, d.BACK_CHUNK), (8, 4))
        self.assertEqual(d.plan_chunks(10, "abcdefghij"),
                         [(4, ""), (4, ""), (2, ""), (0, "abcdefgh"), (0, "ij")])

    def test_gate_rechecked_before_every_chunk(self):
        calls: list = []
        s = d.Session(lambda _p: "", lambda _p: "", lambda b, t: True, 60,
                      gate=lambda cancelled: calls.append(1) or True)
        s._apply("one two three")
        self.assertEqual(len(calls), 3)

    def test_taint_mid_op_keeps_shown_to_sent_chunks(self):
        s: d.Session

        def sink(back, text):
            if text == " two":
                s.taint()          # e.g. Tab pressed while chunk 2 was typing
            return True

        s = d.Session(lambda _p: "", lambda _p: "", sink, 60)
        s._apply("one two three")
        self.assertEqual((s.shown, s.tainted), ("one two", True))

    def test_backspace_chunks_shrink_shown(self):
        s: d.Session
        seen: list[str] = []

        def sink(back, text):
            seen.append(s.shown)
            return True

        s = d.Session(lambda _p: "", lambda _p: "", sink, 60)
        s.shown = "x" * (d.BACK_CHUNK + 2)     # BACK_CHUNK since fix-2 (was CHUNK_CHARS)
        s._apply("")
        self.assertEqual(seen, ["x" * (d.BACK_CHUNK + 2), "xx"])
        self.assertEqual(s.shown, "")

    def test_typer_pins_timing_and_waits_estimate(self):
        sleeps: list[float] = []
        t, proc, _ = make_typer(sleep=sleeps.append)
        self.assertEqual(proc.stdin.getvalue(),
                         "keydelay 2\nkeyhold 8\ntypedelay 2\ntypehold 8\n")
        t.send(2, "ab")
        self.assertEqual(sleeps, [d.dotool_seconds(2, "ab")])
        self.assertAlmostEqual(d.dotool_seconds(2, "ab"), 4 * 0.010 + d.DOTOOL_SLACK_S)
        self.assertAlmostEqual(d.dotool_seconds(0, "ã"), 2 * 0.010 + d.DOTOOL_SLACK_S)

    def test_session_live_until_typing_ends(self):
        # finish() (which clears "live") runs only after the last chunk's send returns,
        # and Typer.send returns only after the estimated dotool time
        in_send, go = threading.Event(), threading.Event()

        def send(back, text):
            in_send.set()
            go.wait(5)

        def script(down, up, other):
            down()
            up()
            self.assertTrue(in_send.wait(5))
            other(15)   # Tab while dotool is still typing chunk 1
            go.set()

        typer, _, logs = run_dictate(script, lambda _p: "Final text.", send=send)
        self.assertEqual(typer.send.call_count, 1)        # chunk 2 never sent
        self.assertTrue(any("tainted=1" in m for m in logs))

    def test_release_signals_preview_stop_before_recorder_stop(self):
        seen: list[bool] = []

        class Rec(FakeRecorder):
            def stop(self):
                seen.append(self._sink.__self__._stop.is_set())

        run_dictate(lambda down, up, other: (down(), up()), lambda _p: "x", recorder=Rec)
        self.assertEqual(seen, [True])


class Typable(unittest.TestCase):
    """fix-1 #3: never send (or count as shown) a char the keymap cannot type."""

    def test_sets(self):
        # contract change (fix-2 R2-2): the built-in default (None) is no longer
        # accepted -- the keymap must be named; "us" is the plain-ASCII one
        us, intl = d.typable_chars("us"), d.typable_chars("us+intl")
        self.assertTrue(set("Hello, it's 42% done!") <= us)
        self.assertFalse({"é", "\t", "\n", "🙂"} & us)
        self.assertTrue(set("ç ã é ÇÃÉ õ ñ ü à â") <= intl)
        self.assertFalse({"🙂", "\t", "ø"} & intl)   # ø typable on intl, but not listed

    def test_untypable_text_taints_and_is_never_shown(self):
        # reviewer probe UNSUPPORTED_ACCOUNTING
        ops: list = []
        logs: list[str] = []
        s = d.Session(lambda _p: "", lambda _p: "", lambda b, t: ops.append((b, t)) or True,
                      60, log=logs.append, typable=d.typable_chars("us"))   # was None
        s._apply("abc🙂")
        s._apply("")
        self.assertEqual((ops, s.shown, s.tainted), ([], "", True))
        self.assertFalse(any("🙂" in m or "abc" in m for m in logs))


class DotoolStderr(unittest.TestCase):
    """fix-1 #4: dotool diagnostics never reach our logs; warnings taint."""

    def test_warnings_counted_never_forwarded(self):
        logs: list[str] = []
        hits: list[int] = []
        stream = io.StringIO("dotool: WARNING: impossible character for layout: ç\n"
                             "dotool: WARNING: something else secret\n")
        d.drain_dotool_stderr(stream, lambda: hits.append(1), logs.append)
        self.assertEqual(hits, [1])
        self.assertEqual(logs, ["dotool warning (1, untypable char)", "dotool warning (2)"])

    def test_typer_pipes_stderr(self):
        _t, _p, popen = make_typer()
        self.assertEqual(popen.call_args.kwargs["stderr"], d.subprocess.PIPE)

    def test_warning_taints_live_session(self):
        holder: dict = {}

        def script(down, up, other):
            down()
            holder["typer_cls"].call_args.kwargs["on_warning"]()
            up()

        typer, _, logs = run_dictate(script, lambda _p: "Final text.", holder=holder)
        typer.send.assert_not_called()
        self.assertTrue(any("tainted=1" in m for m in logs))


class InFlight(unittest.TestCase):
    """fix-2 R2-1b: a chunk may have been turned into shortcuts -- stop trusting it."""

    def test_modifier_down_after_chunk_taints(self):
        # reviewer probe B2 (fable): a modifier is held when a chunk returns
        ops: list = []
        s = d.Session(lambda _p: "", lambda _p: "", lambda b, t: ops.append((b, t)) or True,
                      60, held=lambda: True)
        s._apply("hello wonderful world")
        self.assertEqual((ops, s.tainted), ([(0, "hello")], True))

    def test_modifier_pressed_during_chunk_taints(self):
        s: d.Session
        ops: list = []

        def sink(back, text):
            ops.append((back, text))
            s.modifier_pressed()      # tapped and released inside the chunk
            return True

        s = d.Session(lambda _p: "", lambda _p: "", sink, 60)
        s._apply("hello world")
        self.assertEqual((ops, s.tainted), ([(0, "hello")], True))

    def test_modifier_pressed_between_outputs_does_not_taint(self):
        s = d.Session(lambda _p: "", lambda _p: "", lambda b, t: True, 60)
        s.modifier_pressed()          # e.g. Ctrl tapped while speaking: the gate handles it
        self.assertFalse(s.tainted)

    def test_unreadable_key_state_after_chunk_taints(self):
        def held():
            raise d.KeyStateError(5)

        s = d.Session(lambda _p: "", lambda _p: "", lambda b, t: True, 60, held=held)
        s._apply("hello world")
        self.assertEqual((s.shown, s.tainted), ("hello", True))

    def test_dispatch_reports_modifier_presses(self):
        mods: list = []
        for ev in [(d.EV_KEY, 29, 1), (d.EV_KEY, 29, 2), (d.EV_KEY, 29, 0), (d.EV_KEY, 30, 1)]:
            d.dispatch_key(*ev, 119, lambda: None, lambda: None, lambda c: None,
                           on_modifier=mods.append)
        self.assertEqual(mods, [29])

    def test_modifier_event_during_final_output_taints(self):
        holder: dict = {}
        sent: list = []

        def send(back, text):
            sent.append((back, text))
            holder["watch_kw"]["on_modifier"](29)   # Ctrl pressed while chunk 1 types

        run_dictate(lambda down, up, other: (down(), up()), lambda _p: "Final text.",
                    send=send, holder=holder)
        self.assertEqual(sent, [(0, "Final")])

    def test_watch_gets_on_modifier_and_it_taints(self):
        # fix-4 (R3-3): the test above passes even when dictate() does not hand
        # on_modifier to watch() (KeyError in the final thread, after send)
        holder: dict = {}
        errors: list = []

        def send(back, text):
            holder["watch_kw"]["on_modifier"](29)

        old_hook = threading.excepthook
        threading.excepthook = lambda args: errors.append(args.exc_type)
        try:
            _t, _c, logs = run_dictate(lambda down, up, other: (down(), up()),
                                       lambda _p: "Final text.", send=send, holder=holder)
        finally:
            threading.excepthook = old_hook
        self.assertIn("on_modifier", holder["watch_kw"])
        self.assertEqual(errors, [])
        self.assertTrue(any("tainted: modifier pressed during output" in m for m in logs))


class Startup(unittest.TestCase):
    """fix-2 R2-2 / R2-8: typing mode refuses to start on unsafe preconditions."""

    def _refused(self, **kw):
        with self.assertRaises(d.DictateError) as err:
            run_dictate(lambda *_a: None, lambda _p: "", **kw)
        return str(err.exception)

    def test_keymap_must_be_explicit(self):
        msg = self._refused(env={})
        self.assertIn("DOTOOL_XKB_LAYOUT", msg)

    def test_unsupported_keymap_refused(self):
        # reviewer probe XKB ru: ASCII is not typable there
        self.assertIn("ru", self._refused(env={"DOTOOL_XKB_LAYOUT": "ru"}))

    def test_variant_without_layout_refused(self):
        self._refused(env={"DOTOOL_XKB_VARIANT": "intl"})

    def test_supported_keymaps_start(self):
        for env in ({"DOTOOL_XKB_LAYOUT": "us"}, TYPING_ENV, {"XKB_DEFAULT_LAYOUT": "us"}):
            run_dictate(lambda *_a: None, lambda _p: "", env=env)

    def test_dry_run_needs_no_keymap(self):
        run_dictate(lambda *_a: None, lambda _p: "", env={}, dry_run=True)

    def test_typable_chars_rejects_unsupported(self):
        for keymap in (None, "ru", "br"):
            with self.assertRaises(d.DictateError):
                d.typable_chars(keymap)

    def test_voxtype_active_refused(self):
        self.assertIn("voxtype", self._refused(voxtype=True))

    def test_voxtype_unknown_continues(self):
        _t, _c, logs = run_dictate(lambda *_a: None, lambda _p: "", voxtype=None)
        self.assertTrue(any("voxtype" in m for m in logs))

    def test_voxtype_probe(self):
        def run(out):
            return mock.Mock(stdout=out)

        with mock.patch.object(d.subprocess, "run", return_value=run("active\n")):
            self.assertTrue(d._voxtype_active())
        with mock.patch.object(d.subprocess, "run", return_value=run("inactive\n")):
            self.assertFalse(d._voxtype_active())
        with mock.patch.object(d.subprocess, "run", side_effect=FileNotFoundError):
            self.assertIsNone(d._voxtype_active())


class Shutdown(unittest.TestCase):
    """fix-2 R2-3: exit releases the live session, reaps the recorder, joins workers."""

    def test_exit_with_trigger_held(self):
        # reviewer probe SHUTDOWN (codex): down, then the key loop ends
        seen: dict = {}

        class Rec(FakeRecorder):
            def start(self):
                seen["session"] = self._sink.__self__
                super().start()

            def stop(self):
                seen["stopped"] = True

        typer, _, _ = run_dictate(lambda down, up, other: down(), lambda _p: "x", recorder=Rec)
        session = seen["session"]
        self.assertTrue(seen.get("stopped"))
        self.assertTrue(session._stop.is_set())
        self.assertFalse(session._ticker.is_alive())
        typer.send.assert_not_called()           # no final rewrite on exit

    def test_exit_during_final_pass_skips_rewrite_and_joins_before_close(self):
        in_final, go = threading.Event(), threading.Event()
        order: list = []

        def final(pcm):
            in_final.set()
            go.wait(5)
            order.append("final-done")
            return "Final text."

        def script(down, up, other):
            down()
            up()
            self.assertTrue(in_final.wait(5))
            threading.Timer(0.05, go.set).start()   # final ends during shutdown

        typer, _, _ = run_dictate(script, final, join_final=False,
                                  on_close=lambda: order.append("closed"))
        typer.send.assert_not_called()
        self.assertEqual(order, ["final-done", "closed"])


class TyperStartup(unittest.TestCase):
    """fix-2 R2-4: a dotool that dies at start is an error, with its reason shown."""

    def test_dead_at_start_raises_and_forwards_reason(self):
        logs: list[str] = []
        with self.assertRaises(d.DictateError):
            make_typer(stderr="dotool: ERROR: /dev/uinput: permission denied\n",
                       exit_code=1, log=logs.append)
        self.assertTrue(any("permission denied" in m for m in logs))

    def test_stderr_verbatim_only_before_first_type(self):
        logs: list[str] = []
        lines = iter(["startup note\n", "impossible character for layout: q\n"])
        typed = iter([False, True])
        d.drain_dotool_stderr(lines, lambda: None, logs.append, lambda: next(typed))
        self.assertEqual(logs, ["dotool: startup note",
                                "dotool warning (2, untypable char)"])


class TypedFlag(unittest.TestCase):
    """fix-4 (glm R3 #2): after a `type` command, dotool stderr is counted only."""

    def test_stderr_after_send_never_quotes_text(self):
        sent = threading.Event()

        def stream():
            sent.wait(5)
            yield "dotool: WARNING: could not type 'secret'\n"

        logs: list[str] = []
        # Typer's own stderr reader; dotool "speaks" only after the first `type`
        t, _proc, _ = make_typer(stderr_stream=stream(), log=logs.append)
        t.send(0, "secret")
        sent.set()
        t._stderr.join(5)
        self.assertEqual(logs, ["dotool warning (1)"])


class PreviewUntypable(unittest.TestCase):
    """fix-2 R2-5: an untypable preview is skipped, not fatal; the final still decides."""

    def test_preview_skipped_final_typed(self):
        ops: list = []
        s = d.Session(lambda _p: "", lambda _p: "café", lambda b, t: ops.append((b, t)) or True,
                      60, typable=d.typable_chars("us"))
        s._apply("caf\u00e9 x", preview=True)
        # contract change (tune-fix-1, opus F6): the untypable word is hidden, the
        # rest of the preview still shows (it used to skip the whole preview)
        self.assertEqual((ops, s.tainted, s.shown), ([(0, "x")], False, "x"))
        s._apply("cafe")
        self.assertEqual(s.shown, "cafe")

    def test_untypable_final_still_taints(self):
        s = d.Session(lambda _p: "", lambda _p: "", lambda b, t: True, 60,
                      typable=d.typable_chars("us"))
        s._apply("caf\u00e9")
        self.assertTrue(s.tainted)


class CloseRace(unittest.TestCase):
    """fix-2 R2-6: Ctrl-C while a chunk is being written never raises ValueError."""

    def test_write_after_close_is_a_dictate_error(self):
        t, proc, _ = make_typer()
        proc.stdin = mock.Mock()
        proc.stdin.write.side_effect = ValueError("I/O operation on closed file")
        with self.assertRaises(d.DictateError):
            t.send(0, "x")

    def test_close_waits_for_inflight_send(self):
        in_send, go = threading.Event(), threading.Event()
        order: list = []

        def sleep(_s):
            in_send.set()
            go.wait(5)
            order.append("send-done")

        t, proc, _ = make_typer(sleep=sleep)
        sender = threading.Thread(target=t.send, args=(0, "x"))
        sender.start()
        self.assertTrue(in_send.wait(5))
        closer = threading.Thread(target=lambda: (t.close(), order.append("closed")))
        closer.start()
        go.set()
        sender.join(5)
        closer.join(5)
        self.assertEqual(order, ["send-done", "closed"])


class Folding(unittest.TestCase):
    """fix-3 R2-9: typographic punctuation folded (or allowed) for typing."""

    def test_fold(self):
        self.assertEqual(d.fold_for_typing("a – b — c…"), "a - b - c...")
        self.assertEqual(d.fold_for_typing("I\u2019m \u201cok\u201d"), "I\u2019m \u201cok\u201d")

    def test_curly_quotes_typable_on_intl_only(self):
        quotes = set("\u2018\u2019\u201c\u201d")
        self.assertTrue(quotes <= d.typable_chars("us+intl"))
        self.assertFalse(quotes & d.typable_chars("us"))

    def test_final_with_dashes_and_ellipsis_is_typed_folded(self):
        ops: list = []
        s = d.Session(lambda _p: "", lambda _p: "", lambda b, t: ops.append((b, t)) or True,
                      60, typable=d.typable_chars("us"), fold=d.fold_for_typing)
        s._apply("Wait\u2026 yes \u2014 ok")
        self.assertEqual((s.shown, s.tainted), ("Wait... yes - ok", False))

    def test_preview_and_final_diff_on_folded_text(self):
        # preview shown folded; the final's identical prefix must not be retyped
        ops: list = []
        s = d.Session(lambda _p: "", lambda _p: "", lambda b, t: ops.append((b, t)) or True,
                      60, typable=d.typable_chars("us+intl"), fold=d.fold_for_typing)
        s._apply("so\u2026 I\u2019m", preview=True)
        ops.clear()
        s._apply("so\u2026 I\u2019m done")
        self.assertEqual(ops, [(0, " done")])

    def test_curly_quote_final_typed_on_intl(self):
        # glm probe B7: U+2019 in the final used to taint
        _t, _c, logs = run_dictate(lambda down, up, other: (down(), up()),
                                   lambda _p: "I\u2019m in.")
        self.assertTrue(any("tainted=0" in m for m in logs))

    def test_digest_is_of_unfolded_final(self):
        s = d.Session(lambda _p: "", lambda _p: "a\u2026", lambda b, t: True, 60,
                      typable=d.typable_chars("us"), fold=d.fold_for_typing)
        s.stats = {"previews": 0, "skipped": 0, "max_pass": 0.0}
        s.feed(SPEECH)
        self.assertEqual(s.stop(), "a\u2026")
        self.assertEqual(s.stats["digest"], d.text_digest("a\u2026"))


class CapsLock(unittest.TestCase):
    """fix-3 R2-11: Caps Lock latched inverts case -> taint, never type."""

    def test_led_capsl_constant(self):
        # input-event-codes.h: #define LED_CAPSL 0x01 (fix-4, glm N36)
        self.assertEqual(d.LED_CAPSL, 1)

    def test_caps_lock_on_taints_before_output(self):
        ops: list = []
        logs: list[str] = []
        s = d.Session(lambda _p: "", lambda _p: "", lambda b, t: ops.append((b, t)) or True,
                      60, log=logs.append, caps=lambda: True)
        s._apply("Hello")
        self.assertEqual((ops, s.tainted), ([], True))
        self.assertTrue(any("caps lock" in m for m in logs))

    def test_caps_lock_unreadable_fails_closed(self):
        def caps():
            raise d.KeyStateError(19)

        s = d.Session(lambda _p: "", lambda _p: "", lambda b, t: True, 60, caps=caps)
        s._apply("Hello")
        self.assertEqual((s.shown, s.tainted), ("", True))

    def test_led_read(self):
        kb = object.__new__(d.Keyboards)
        kb.fds = [3]

        def ioctl(fd, req, buf):
            self.assertEqual(req, d._eviocgled(len(buf)))
            buf[0] = 1 << d.LED_CAPSL
            return 0

        with mock.patch.object(d.fcntl, "ioctl", side_effect=ioctl):
            self.assertTrue(kb.caps_lock_on())
        with mock.patch.object(d.fcntl, "ioctl", return_value=0):
            self.assertFalse(kb.caps_lock_on())
        with mock.patch.object(d.fcntl, "ioctl", side_effect=OSError(19, "gone")), \
                self.assertRaises(d.KeyStateError):
            kb.caps_lock_on()

    def test_eviocgled_number(self):
        # _IOC(_IOC_READ, 'E', 0x19, 8)
        self.assertEqual(d._eviocgled(8), 0x80084519)

    def test_wiring_uses_caps_state(self):
        def setup(kb):
            kb.caps_lock_on.return_value = True

        typer, _, logs = run_dictate(lambda down, up, other: (down(), up()),
                                     lambda _p: "Final text.", kb_setup=setup)
        typer.send.assert_not_called()
        self.assertTrue(any("tainted=1" in m for m in logs))


class GuardWiring(unittest.TestCase):
    """fix-3 R2-10: kill mutants that unwire guards in dictate()."""

    def test_sessions_get_the_modifier_gate(self):
        polls: list = []

        def setup(kb):
            def held():
                polls.append(1)
                return len(polls) <= 3   # held for 3 polls, then clear for good
            kb.modifiers_down.side_effect = held

        sent_at: list = []
        run_dictate(lambda down, up, other: (down(), up()), lambda _p: "Final text.",
                    send=lambda b, t: sent_at.append(len(polls)), kb_setup=setup)
        self.assertTrue(sent_at)
        self.assertGreaterEqual(sent_at[0], 4)

    def test_sessions_get_the_after_chunk_check(self):
        states = iter([False, True])   # clear at the gate, held after chunk 1

        def setup(kb):
            kb.modifiers_down.side_effect = lambda: next(states, True)

        typer, _, logs = run_dictate(lambda down, up, other: (down(), up()),
                                     lambda _p: "Final text.", kb_setup=setup)
        self.assertEqual(typer.send.call_count, 1)
        self.assertTrue(any("modifier down after output" in m for m in logs))

    def test_sessions_get_the_typable_set(self):
        typer, _, logs = run_dictate(lambda down, up, other: (down(), up()),
                                     lambda _p: "Final \u00e7 text.",
                                     env={"DOTOOL_XKB_LAYOUT": "us"})
        typer.send.assert_not_called()
        self.assertTrue(any("untypable" in m for m in logs))

    def test_dry_run_does_not_fold(self):
        # folding is a typing concern: a dry run logs the transcript's own length
        _t, _c, logs = run_dictate(lambda down, up, other: (down(), up()),
                                   lambda _p: "a\u2026", dry_run=True, env={})
        self.assertEqual([m for m in logs if m.startswith("  op")], ["  op back=0 type=2"])

    def test_sessions_get_the_fold(self):
        typer, _, _ = run_dictate(lambda down, up, other: (down(), up()),
                                  lambda _p: "a\u2026", env={"DOTOOL_XKB_LAYOUT": "us"})
        self.assertEqual(typer.send.call_args_list, [mock.call(0, "a...")])

    def test_modifier_trigger_refused_for_the_grab_reason(self):
        # independent of dotool on PATH, devices and groups
        with mock.patch.object(d.shutil, "which", return_value="/x/dotool"), \
                mock.patch.dict(os.environ, TYPING_ENV), \
                mock.patch.object(d, "find_keyboards") as find, \
                mock.patch.object(d, "Keyboards") as kbs, \
                self.assertRaises(d.DictateError) as err:
            d.dictate(key="RIGHTCTRL")
        self.assertIn("grab", str(err.exception))
        find.assert_not_called()
        kbs.assert_not_called()

    def test_shutdown_sets_stop(self):
        stop = threading.Event()
        state = {"session": None, "recorder": None, "live": None, "finisher": None}
        d._shutdown(state, stop, mock.Mock(), None)
        self.assertTrue(stop.is_set())

    def test_shutdown_cancels_a_gate_wait_outside_any_session(self):
        # the gate's own shutdown path, used through dictate()'s stop event
        stop = threading.Event()
        gate = d.make_gate(lambda: True, stop, poll=0.001)
        t = threading.Thread(target=lambda: gate(lambda: False), daemon=True)
        t.start()
        d._shutdown({"session": None, "recorder": None, "live": None, "finisher": None},
                    stop, mock.Mock(), None)
        t.join(5)
        self.assertFalse(t.is_alive())

    def test_preview_dictate_error_is_caught_and_logged(self):
        errors: list = []
        logs: list[str] = []
        old_hook = threading.excepthook
        threading.excepthook = lambda args: errors.append(args.exc_type)
        try:
            def sink(back, text):
                raise d.DictateError("dotool exited")

            s = d.Session(lambda _p: "word word", lambda _p: "", sink, 0.001, log=logs.append)
            s.feed(SPEECH)
            s._prev_hyp = "word word"
            s.start()
            assert s._ticker is not None
            s._ticker.join(5)
            self.assertFalse(s._ticker.is_alive())   # ticker returned on its own
        finally:
            threading.excepthook = old_hook
        self.assertEqual(errors, [])
        self.assertTrue(any(m.startswith("preview error:") for m in logs))

    def test_no_timeout_even_when_the_clock_races(self):
        # a wall-clock deadline (time.monotonic/time.time) would give up here
        import itertools
        fast = itertools.count(0, 1000)
        states = iter([True] * 50 + [False])
        with mock.patch.object(d.time, "monotonic", side_effect=lambda: next(fast)), \
                mock.patch.object(d.time, "time", side_effect=lambda: next(fast)):
            self.assertTrue(d.wait_modifiers_clear(lambda: next(states),
                                                   sleep=lambda _s: None))



class FakeRecorder:
    def __init__(self, sink):
        self._sink = sink

    def start(self):
        self._sink(SPEECH)

    def stop(self):
        pass


TYPING_ENV = {"DOTOOL_XKB_LAYOUT": "us", "DOTOOL_XKB_VARIANT": "intl"}


def run_dictate(script, final, dry_run=False, send=None, recorder=None, holder=None,
                env=None, voxtype: bool | None = False, join_final=True, preview=None,
                on_close=None, kb_setup=None, preview_mode=None):
    """dictate() with every seam mocked; ``script(down, up, other)`` drives the keys.

    ``holder["typer_cls"]`` is the Typer class mock, set before the script runs.
    Returns (typer mock, Typer class mock, log lines) after the final thread ends.
    """
    kb, typer, logs = mock.Mock(), mock.Mock(), []
    kb.modifiers_down.return_value = False
    kb.caps_lock_on.return_value = False
    if kb_setup is not None:
        kb_setup(kb)

    def watch(code, down, up, other, stop, **kw):
        # watch() returning = shutdown, which cancels gate waits: let the final
        # thread finish first, as a real session would before Ctrl-C
        if holder is not None:
            holder["watch_kw"] = kw
        script(down, up, other)
        for t in threading.enumerate():
            if join_final and t.name == "dictate-final":
                t.join(5)

    kb.watch.side_effect = watch
    if send is not None:
        typer.send.side_effect = send
    if on_close is not None:
        typer.close.side_effect = on_close
    with mock.patch.object(d, "find_keyboards", return_value=["/dev/input/event0"]), \
            mock.patch.object(d, "Keyboards", return_value=kb), \
            mock.patch.object(d, "Typer", return_value=typer) as typer_cls, \
            mock.patch.object(d, "_resolve_dotool", return_value="dotool"), \
            mock.patch.object(d, "_preview_engine",
                              return_value=preview or (lambda pcm: "")), \
            mock.patch.object(d, "_final_engine", return_value=final), \
            mock.patch.object(d, "Session", wraps=d.Session) as session_cls, \
            mock.patch.object(d, "Recorder", recorder or FakeRecorder), \
            mock.patch.object(d, "_voxtype_active", return_value=voxtype), \
            mock.patch.dict(os.environ, TYPING_ENV if env is None else env, clear=True), \
            mock.patch.object(d, "_log", logs.append):
        if holder is not None:
            holder["typer_cls"] = typer_cls
            holder["session_cls"] = session_cls
        d.dictate(dry_run=dry_run, interval=60, preview_mode=preview_mode)
    return typer, typer_cls, logs


class Wiring(unittest.TestCase):
    """dictate() with devices, dotool, audio and engines mocked at the seams."""

    def _dictate(self, script, final, dry_run=False):
        return run_dictate(script, final, dry_run=dry_run)

    def test_final_text_is_typed(self):
        typer, _, logs = self._dictate(lambda down, up, other: (down(), up()),
                                       lambda pcm: "Final text.")
        self.assertEqual(typer.send.call_args_list,      # chunked (fix-1 #2)
                         [mock.call(0, "Final"), mock.call(0, " text.")])
        self.assertTrue(any("tainted=0" in m for m in logs))
        typer.close.assert_called_once()

    def test_key_pressed_while_final_pass_runs_taints(self):
        in_final, go = threading.Event(), threading.Event()

        def final(pcm):
            in_final.set()
            go.wait(5)
            return "Final text."

        def script(down, up, other):
            down()
            up()
            self.assertTrue(in_final.wait(5))
            other(30)   # user typed after release, before the rewrite landed
            go.set()

        typer, _, logs = self._dictate(script, final)
        typer.send.assert_not_called()
        self.assertTrue(any("tainted=1" in m for m in logs))

    def test_dry_run_types_nothing_and_logs_no_text(self):
        typer, typer_cls, logs = self._dictate(lambda down, up, other: (down(), up()),
                                               lambda pcm: "Final text.", dry_run=True)
        typer_cls.assert_not_called()
        # chunked (fix-1 #2): "Final" + " text."
        self.assertEqual([m for m in logs if m.startswith("  op")],
                         ["  op back=0 type=5", "  op back=0 type=6"])
        self.assertFalse(any("Final" in m for m in logs))


if __name__ == "__main__":
    unittest.main()
