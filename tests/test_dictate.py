"""Tests for scribe.dictate -- stdlib unittest, engines and devices mocked at the seams."""
from __future__ import annotations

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
            self.assertEqual(d._resolve_key(None), 97)

    def test_empty_env_counts_as_unset(self):
        env = {"SCRIBE_DICTATE_KEY": "", "SCRIBE_DICTATE_INTERVAL": "",
               "SCRIBE_DICTATE_LANGUAGE": "", "SCRIBE_DICTATE_PREVIEW_MODEL": ""}
        with mock.patch.dict(os.environ, env):
            self.assertEqual(d._resolve_key(None), 97)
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
        s = d.Session(preview, final, lambda b, t: ops.append((b, t)), interval=60)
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
        self.assertEqual(ops, [(0, "hello"), (5, "Hello world.")])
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
        s = d.Session(preview, final, lambda b, t: ops.append((b, t)), interval=0.01)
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


if __name__ == "__main__":
    unittest.main()
