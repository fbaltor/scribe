"""Tests for scribe.dictate_replay -- stdlib only, engines faked at the seam."""
from __future__ import annotations

import io
import json
import struct
import tempfile
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from scribe import dictate as d
from scribe import dictate_replay as r

SPEECH_1S = struct.pack("<h", 8000) * d.RATE


class FakeTimer:
    """perf_counter stand-in: engines advance it by their pretend cost."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def fake_preview(timer, cost, script):
    """Preview engine returning ``script[i]`` on its i-th call, costing ``cost`` s."""
    calls = iter(script)

    def run(_pcm, _shown):
        timer.now += cost
        return next(calls)
    return run


def fake_final(timer, cost, text):
    def run(_pcm):
        timer.now += cost
        return text
    return run


class Clip(unittest.TestCase):
    def test_roundtrip_and_format_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "a.wav"
            good.write_bytes(d.wav_bytes(SPEECH_1S))
            self.assertEqual(r.read_clip(good), SPEECH_1S)
            bad = Path(tmp) / "b.wav"
            with wave.open(str(bad), "wb") as w:
                w.setnchannels(2)
                w.setsampwidth(2)
                w.setframerate(8000)
                w.writeframes(b"\0\0\0\0")
            with self.assertRaises(r.ReplayError):
                r.read_clip(bad)
            with self.assertRaises(r.ReplayError):
                r.read_clip(Path(tmp) / "missing.wav")


class WordMetrics(unittest.TestCase):
    def test_first_disagreement(self):
        self.assertIsNone(r.first_disagreement(["a", "b"], ["a", "b", "c"]))
        self.assertEqual(r.first_disagreement(["So,", "we", "go"], ["so", "we", "went"]), 2)
        self.assertEqual(r.first_disagreement(["x"], ["y"]), 0)

    def test_word_errors(self):
        self.assertEqual(r.word_errors("a b c", "a b c"), (0, 3))
        self.assertEqual(r.word_errors("a b c", "a x c"), (1, 3))       # substitution
        self.assertEqual(r.word_errors("a b c", "a c"), (1, 3))         # deletion
        self.assertEqual(r.word_errors("A, b.", "a b d"), (1, 2))       # normalized, insertion
        self.assertEqual(r.word_errors("", "a"), (1, 0))


class Policies(unittest.TestCase):
    def test_calm_is_the_live_rule(self):
        hyps = ["I want to", "I want two"]
        self.assertEqual(r.policy_calm("", hyps), d.next_preview("", hyps[0], hyps[1]))

    def test_calm_freezes_when_a_shown_word_is_reworded(self):
        # the observed mechanism: pass 3 rewords shown word 2, so nothing grows
        self.assertEqual(r.policy_calm("we go to", ["we go to the", "we went to the shop"]),
                         "we go to")

    def test_tail_grows_past_a_reworded_shown_word(self):
        self.assertEqual(r.policy_tail("we go to", ["we go to the shop now",
                                                    "we went to the shop then"]),
                         "we go to the shop")

    def test_agree2of3_survives_one_flipped_pass(self):
        hyps = ["a b c", "x y c", "a b c d"]          # middle pass flipped the start
        self.assertEqual(r.policy_calm("", hyps), "")
        self.assertEqual(r.policy_agree2of3("", hyps), "a b c")
        self.assertEqual(r.policy_agree2of3("", ["a b"]), "")

    def test_holdback(self):
        hb2 = r.make_policy_holdback(2)
        self.assertEqual(hb2("", ["a b c d"]), "a b")
        self.assertEqual(hb2("a b", ["x y"]), "a b")              # never shrinks/changes
        self.assertEqual(hb2("a", ["z b c d e"]), "a b c")        # shown word kept as is


class Simulate(unittest.TestCase):
    def test_ticks_follow_live_timing(self):
        # live: next tick starts `interval` after the previous pass *ended*
        timer = FakeTimer()
        rep = r.simulate(SPEECH_1S * 5, fake_preview(timer, 0.5, ["a b", "a b c", "a b c d"]),
                         fake_final(timer, 0.7, "A b c d e."), 1.0, timer=timer,
                         policy=d.next_preview)   # calm pinned (default is revise since tune-2)
        # contract change (tune-fix-1 T1): a tick's typing time delays the next tick
        typed_ab = d.dotool_seconds(0, "a") + d.dotool_seconds(0, " b")
        typed_c = d.dotool_seconds(0, " c")
        t3 = 3.0 + typed_ab + 1.0
        self.assertEqual([round(t.t, 2) for t in rep.ticks],
                         [1.5, round(3.0 + typed_ab, 2), round(t3 + 0.5 + typed_c, 2)])
        self.assertEqual([round(t.audio_s, 2) for t in rep.ticks], [1.0, 2.5, round(t3, 2)])
        self.assertEqual([t.hyp_words for t in rep.ticks], [2, 3, 4])
        self.assertEqual([t.shown_words for t in rep.ticks], [0, 2, 3])
        self.assertAlmostEqual(rep.final_s, 0.7)
        self.assertAlmostEqual(rep.final_latency, 0.7)

    def test_pass_landing_after_release_is_discarded(self):
        timer = FakeTimer()
        rep = r.simulate(SPEECH_1S * 2 + SPEECH_1S[: d.BYTES_PER_SEC // 2],   # 2.5 s
                         fake_preview(timer, 2.0, ["late words"]),
                         fake_final(timer, 0.3, "Final."), 1.0, timer=timer)
        self.assertEqual(rep.shown_at_release, 0)
        self.assertAlmostEqual(rep.wait_s, 0.5)
        self.assertAlmostEqual(rep.final_latency, 0.8)
        self.assertEqual((rep.final_back, rep.final_typed), (0, len("Final.")))

    def test_disagreement_positions_recorded(self):
        timer = FakeTimer()
        rep = r.simulate(SPEECH_1S * 3 + SPEECH_1S[: d.BYTES_PER_SEC // 2],   # 3 passes
                         fake_preview(timer, 0.1, ["we go to", "we go to the", "we went to x"]),
                         fake_final(timer, 0.1, "We went."), 1.0, timer=timer)
        ran = [t for t in rep.ticks if t.ran]
        self.assertEqual([t.first_diff for t in ran], [None, None, 1])
        self.assertEqual(ran[2].shown_diff, 1)       # contradicts shown "we go to"

    def test_score_calm_matches_the_real_session(self):
        timer = FakeTimer()
        script = ["one two", "one two three", "one too three four"] + \
            ["one too three four five"] * 10
        rep = r.simulate(SPEECH_1S * 8, fake_preview(timer, 0.2, script),
                         fake_final(timer, 0.4, "One two three four five."), 1.0, timer=timer,
                         policy=d.next_preview)   # calm pinned (default is revise since tune-2)
        calm = r.score_policy(rep, r.policy_calm)
        self.assertEqual(calm["shown_at_release"], rep.shown_at_release)
        self.assertEqual(calm["final_words"], 5)
        self.assertGreater(r.score_policy(rep, r.policy_tail)["shown_at_release"],
                           calm["shown_at_release"])

    def test_score_revise_matches_the_real_session_default(self):
        timer = FakeTimer()
        script = ["one two", "one too three", "one two three four"] + \
            ["one two three four five"] * 10
        rep = r.simulate(SPEECH_1S * 8, fake_preview(timer, 0.2, script),
                         fake_final(timer, 0.4, "One two three four five."), 1.0, timer=timer)
        self.assertEqual(r.score_policy(rep, r.policy_revise)["shown_at_release"],
                         rep.shown_at_release)
        self.assertEqual(r.score_policy(rep, r.policy_revise)["preview_backspaces"],
                         rep.preview_back)
        self.assertGreater(rep.preview_back, 0)          # "too" was revised

    def test_runaway_pass_is_dropped_like_the_session(self):
        timer = FakeTimer()
        script = ["a b c", "loop " * 60, "a b c d"] + ["a b c d e"] * 10
        rep = r.simulate(SPEECH_1S * 6, fake_preview(timer, 0.1, script),
                         fake_final(timer, 0.1, "A b c d e."), 1.0, timer=timer)
        self.assertEqual([t.dropped for t in rep.ticks if t.ran][:3], [False, True, False])
        self.assertNotIn("loop " * 60, rep.hyps)

    def test_final_typing_time_estimate(self):
        timer = FakeTimer()
        rep = r.simulate(SPEECH_1S * 2, fake_preview(timer, 5.0, ["x"]),
                         fake_final(timer, 0.1, "Hello world."), 1.0, timer=timer)
        chunks = d.plan_chunks(0, "Hello world.")
        self.assertAlmostEqual(rep.final_typing_s, sum(d.dotool_seconds(b, t) for b, t in chunks))

    def test_preview_typing_time_advances_the_clock(self):
        # tune-fix-1 T1: live, Typer.send sleeps dotool_seconds per chunk on the
        # ticker thread, so the next tick starts `interval` after typing ends
        timer = FakeTimer()
        rep = r.simulate(SPEECH_1S * 6, fake_preview(timer, 0.5, ["aaaa bbbb cccc"] * 20),
                         fake_final(timer, 0.1, "Done."), 1.0, timer=timer)
        typing = sum(d.dotool_seconds(b, t) for b, t in d.plan_chunks(0, "aaaa bbbb"))
        ran = [t for t in rep.ticks if t.ran]
        self.assertAlmostEqual(ran[0].t, 1.5 + typing)          # pass end + its typing
        self.assertAlmostEqual(ran[1].t, ran[0].t + 1.0 + 0.5)  # nothing new to type

    def test_release_during_preview_typing_cancels_the_rest(self):
        # the clip ends while the preview op is typing: remaining chunks are dropped
        timer = FakeTimer()
        hyp = "alpha bravo charlie delta"                    # shows 3 words, 3 chunks
        rep = r.simulate(SPEECH_1S + SPEECH_1S[: 2 * d.BYTES_PER_SEC // 5],  # 1.4 s
                         fake_preview(timer, 0.3, [hyp] * 5),
                         fake_final(timer, 0.1, "Done."), 1.0, timer=timer)
        # pass ends 1.3; chunk 1 ends 1.38, chunk 2 ends 1.47 (>= 1.4: released)
        self.assertEqual(rep.shown_at_release, 2)

    def test_policy_scores_use_the_typing_guards(self):
        # review round 2, R2-E (codex probe): the Session showed 2 words, the
        # offline score 3 -- scoring skipped the fold and the typable-word hiding
        timer = FakeTimer()
        hyp = "so\u2026 caf\u00e9 \u263a ok then"
        rep = r.simulate(SPEECH_1S * 4, fake_preview(timer, 0.1, [hyp] * 20),
                         fake_final(timer, 0.1, "So\u2026 done."), 1.0, timer=timer)
        score = r.score_policy(rep, r.policy_revise)
        self.assertEqual(score["shown_at_release"], rep.shown_at_release)
        self.assertEqual(score["preview_typed"], rep.preview_typed)

    def test_audio_is_fed_during_the_pass_and_typing(self):
        # review round 4, H1: live, capture keeps feeding while the engine runs and
        # while dotool types; the replay must interleave the same way
        timer = FakeTimer()
        rep = r.simulate(SPEECH_1S * 8, fake_preview(timer, 0.5, ["alpha bravo charlie"] * 20),
                         fake_final(timer, 0.1, "Done."), 1.0, timer=timer)
        ran = [t for t in rep.ticks if t.ran]
        first = ran[0]
        self.assertAlmostEqual(first.audio_s, 1.0)
        self.assertAlmostEqual(first.audio_after_s, 1.5)   # pass end, not tick start
        self.assertGreater(ran[1].audio_s, first.t)          # typing time was fed too
        self.assertFalse(any(rep.hyp_slid))                  # < 29 s: never slid

    def test_policy_scores_cancel_chunks_at_release(self):
        # review round 3, R2-E' (codex probe): a 1.4 s clip whose pass ends at 1.3 s;
        # the Session cancels the third chunk at release, the score must too
        timer = FakeTimer()
        rep = r.simulate(SPEECH_1S + SPEECH_1S[: 2 * d.BYTES_PER_SEC // 5],
                         fake_preview(timer, 0.3, ["alpha bravo charlie delta"] * 5),
                         fake_final(timer, 0.1, "Done."), 1.0, timer=timer)
        score = r.score_policy(rep, r.policy_revise)
        self.assertEqual(rep.shown_at_release, 2)
        self.assertEqual(score["shown_at_release"], rep.shown_at_release)
        self.assertEqual(score["preview_typed"], rep.preview_typed)
        assert rep.first_typed_t is not None
        self.assertEqual(score["first_word_s"], round(rep.first_typed_t, 2))

    def test_policy_scores_pass_the_slide_signal(self):
        # past 29 s the scored revise policy must see the same slide signal as live
        timer = FakeTimer()
        rate = 2.0

        def preview(pcm, shown):
            timer.now += 0.3
            return " ".join(f"w{i}" for i in range(int(len(pcm) / d.BYTES_PER_SEC * rate)))

        def preview_by_time(pcm, shown):
            timer.now += 0.3
            end_s = rep_fed["b"] / d.BYTES_PER_SEC if rep_fed["b"] else len(pcm) / d.BYTES_PER_SEC
            start_s = max(0.0, end_s - len(pcm) / d.BYTES_PER_SEC)
            return " ".join(f"w{i}" for i in range(int(start_s * rate), int(end_s * rate)))

        rep_fed = {"b": 0}
        rep = r.simulate(SPEECH_1S * 3, preview, fake_final(timer, 0.1, "x"), 1.0, timer=timer)
        self.assertEqual(len(rep.hyp_slid), len(rep.hyps))
        self.assertFalse(any(rep.hyp_slid))
        timer = FakeTimer()
        rep = r.simulate(SPEECH_1S * 33, preview_by_time, fake_final(timer, 0.1, "x"), 1.0,
                         timer=timer, feed_probe=rep_fed)
        self.assertTrue(any(rep.hyp_slid))
        score = r.score_policy(rep, r.policy_revise)
        self.assertEqual(score["shown_at_release"], rep.shown_at_release)
        self.assertGreater(rep.shown_at_release, int(30 * rate))

    def test_policy_scores_delay_passes_behind_typing(self):
        # a scored policy that types longer than the run's pushes its next pass back
        hyp1 = " ".join(f"word{i:02d}" for i in range(20))
        hyp2 = hyp1 + " word20"
        rep = r.Replay(clip_s=30.0, hyps=[hyp1, hyp2], hyp_times=[1.0, 1.2],
                       hyp_slid=[False, False], final=hyp2)
        score = r.score_policy(rep, r.policy_revise)
        typing = sum(d.dotool_seconds(b, t)
                     for b, t in d.plan_chunks(0, " ".join(hyp1.split()[:-1])))
        self.assertAlmostEqual(score["curve"][1][0], round(1.0 + typing, 2))

    def test_policy_scores_drop_passes_after_release(self):
        rep = r.Replay(clip_s=3.0, hyps=["a b c", "a b c d e"], hyp_times=[1.0, 5.0],
                       hyp_slid=[False, False], final="A b c d e.")
        score = r.score_policy(rep, r.policy_revise)
        self.assertEqual((score["passes"], score["shown_at_release"]), (1, 2))

    def test_typing_form_is_shared_with_the_session(self):
        typable = d.typable_chars("us")
        self.assertEqual(d.preview_typing_form("a\u2026 caf\u00e9 b", d.fold_for_typing, typable),
                         ("a... b", 1))
        self.assertEqual(d.preview_typing_form("x y", lambda t: t, None), ("x y", 0))

    def test_keymap_typable_and_fold_like_typing_mode(self):
        # tune-fix-1 T3: replay types what live would (us+intl default)
        timer = FakeTimer()
        hyp = "so\u2026 caf\u00e9 \u263a ok"
        rep = r.simulate(SPEECH_1S * 4, fake_preview(timer, 0.1, [hyp] * 20),
                         fake_final(timer, 0.1, "So\u2026 done."), 1.0, timer=timer)
        self.assertEqual(rep.keymap, "us+intl")
        self.assertEqual(rep.shown_at_release, 2)              # "so..." "café"; emoji hidden
        self.assertTrue(rep.shown_chars_at_release >= len("so... caf\u00e9"))
        timer = FakeTimer()
        rep = r.simulate(SPEECH_1S * 4, fake_preview(timer, 0.1, ["caf\u00e9 au lait x"] * 20),
                         fake_final(timer, 0.1, "Cafe."), 1.0, timer=timer, keymap="us")
        self.assertEqual(rep.shown_at_release, 2)              # "au lait"; café hidden

    def test_silence_runs_no_pass(self):
        timer = FakeTimer()
        preview = mock.Mock()
        rep = r.simulate(b"\0\0" * d.RATE * 3, preview, fake_final(timer, 0.1, ""), 1.0,
                         timer=timer)
        preview.assert_not_called()
        self.assertFalse(any(t.ran for t in rep.ticks))


class Cli(unittest.TestCase):
    def _run(self, *extra):
        timer = FakeTimer()
        engines = (fake_preview(timer, 0.1, ["secret words"] * 50),
                   fake_final(timer, 0.2, "Secret words here."))
        out, err = io.StringIO(), io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "c.wav"
            clip.write_bytes(d.wav_bytes(SPEECH_1S * 3))
            with mock.patch.object(r, "_engines", return_value=engines), \
                    mock.patch.object(r, "_reference", return_value="secret words here"), \
                    redirect_stdout(out), redirect_stderr(err):
                r.main([str(clip), *extra])
        return out.getvalue(), err.getvalue()

    def test_counts_only_by_default(self):
        out, err = self._run("--ticks", "--reference-model", "x")
        self.assertNotIn("secret", (out + err).lower())
        self.assertIn("wer=0.0", out)

    def test_json(self):
        out, _ = self._run("--json", "--runs", "2")
        rows = [json.loads(line) for line in out.splitlines()]
        self.assertEqual([row["run"] for row in rows], [0, 1])
        self.assertEqual(set(rows[0]["policies"]), set(r.POLICIES))
        self.assertNotIn("secret", out.lower())

    def test_fallback_and_mode_flags(self):
        timer = FakeTimer()
        engines = (fake_preview(timer, 0.1, ["w"] * 50), fake_final(timer, 0.2, "W."))
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "c.wav"
            clip.write_bytes(d.wav_bytes(SPEECH_1S * 3))
            with mock.patch.object(r, "_engines", return_value=engines) as eng, \
                    mock.patch.object(r, "simulate", wraps=r.simulate) as sim, \
                    redirect_stdout(io.StringIO()):
                r.main([str(clip), "--fallback", "--preview-mode", "calm"])
        self.assertFalse(eng.call_args.kwargs["temp0"])
        self.assertIs(sim.call_args.kwargs["policy"], d.next_preview)

    def test_keymap_flag(self):
        timer = FakeTimer()
        engines = (fake_preview(timer, 0.1, ["w"] * 50), fake_final(timer, 0.2, "W."))
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "c.wav"
            clip.write_bytes(d.wav_bytes(SPEECH_1S * 3))
            with mock.patch.object(r, "_engines", return_value=engines), \
                    mock.patch.object(r, "simulate", wraps=r.simulate) as sim, \
                    redirect_stdout(io.StringIO()):
                r.main([str(clip), "--keymap", "us"])
        self.assertEqual(sim.call_args.kwargs["keymap"], "us")

    def test_replay_preview_decode_mirrors_live(self):
        import sys

        class Seg:
            def __init__(self, text, nsp, lp):
                self.text, self.no_speech_prob, self.avg_logprob = text, nsp, lp

        calls: list = []

        class Model:
            def transcribe(self, *_a, **kw):
                calls.append(kw)
                return iter([Seg(" keep ", 0.1, -0.3), Seg(" quiet ", 0.9, -1.5)]), None

        with mock.patch.dict(sys.modules, {"numpy": mock.MagicMock()}), \
                mock.patch("scribe.transcribe._load_model", return_value=Model()), \
                mock.patch.object(d, "_final_engine", return_value=lambda p: ""):
            prev, _ = r._engines("tiny", "base", "en", 1, False, 5, None, True)
            self.assertEqual(prev(b"\0\0", ""), "keep")
            self.assertEqual(list(calls[-1]["temperature"]), list(d.PREVIEW_TEMPERATURES))
            self.assertIsNone(calls[-1]["no_speech_threshold"])
            prev, _ = r._engines("tiny", "base", "en", 1, False, 5, None, True, temp0=False)
            prev(b"\0\0", "")
            self.assertEqual(len(calls[-1]["temperature"]), 6)    # faster-whisper default

    def test_show_text_goes_to_stderr_only(self):
        out, err = self._run("--show-text")
        self.assertIn("secret", err)
        self.assertNotIn("secret", out.lower())


if __name__ == "__main__":
    unittest.main()
