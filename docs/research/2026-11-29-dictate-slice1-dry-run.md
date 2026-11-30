# `scribe dictate` slice 1 — dry-run measurements (2026-11-29)

Follows `2026-11-29-dictation-live-preview.md`. Spec:
`~/.claude/plans/2026-11-29-scribe-dictate-live-preview.md`.

Setup: `scribe dictate --dry-run --save-clips recordings/dictate-test`. Right Ctrl
was read from `/dev/input` without a grab (laptop keyboard, plus a second keyboard
hot-plugged between runs), with `pw-record` raw capture. Preview was `tiny` beam 1
every 0.8 s; final was `serve._transcribe_bytes` (`base`, beam 5, VAD, `en`). Four
real English clips. Counts only; no transcript text is recorded here.

| clip | audio | preview passes | pass time | final latency | wait on in-flight pass | parity with serve |
|---|---|---|---|---|---|---|
| 1 | 3.3 s | 1 | 1.82 s (cold) | 1.24 s | 0.00 s | hash equal |
| 2 | 3.9 s | 1 | 1.04 s | 2.47 s | 1.01 s | hash equal |
| 3 | 9.7 s | 7 | 0.41–0.53 s | 0.99 s | 0.00 s | hash equal |
| 4 | 22.3 s | 17 | 0.37–0.58 s | 2.92 s | 0.00 s | hash equal |

Parity check: each saved clip was POSTed to the running `scribe serve`
(`language=en`), and the sha256[:12] of `text` was compared with dictate's logged
digest. All 4 matched.

## Finding: exact word comparison stalls the calm preview

Clip 4 showed 2 words for about 20 s, against a final of 40 words. An offline
replay of the saved clips through `tiny` at 1.25 s steps printed only word counts
and divergence indices. It showed that consecutive hypotheses diverged at an
already-shown word on case or punctuation alone. The calm rule (grow only when
the shown words are a prefix of the stable words) then never fired again.

| clip | words shown per tick (exact) | (case/punct-insensitive) |
|---|---|---|
| 3 | 0 0 0 0 1 1 5 | 0 0 0 0 1 1 5 |
| 4 | 0 3 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 | 0 4 6 7 7 10 14 15 15 18 20 23 23 25 25 25 26 |

Fix (same commit): compare words case- and punctuation-insensitively. Already
shown words keep their spelling, and new words take the latest pass's spelling.

Still open:
- **Clip 3:** `tiny` keeps changing the *first* word in early passes (divergence
  index 0 for 3 ticks), so the preview starts late. Normalization does not help
  here.
- **Lag:** with the fix, the preview trails speech by about 3–4 s of words at
  release (26 of 40 shown).
- **Release waits:** a release can wait for an in-flight pass (clip 2: 1.0 s).
  Passes are 0.4–0.6 s when warm, so a cold first pass is the main cost. Warm the
  preview model once at startup.
