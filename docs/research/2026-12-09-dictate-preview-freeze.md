# `scribe dictate` — why the live preview freezes (2026-12-09)

Follows `2026-11-29-dictate-slice1-dry-run.md`. Spec:
`~/.claude/plans/2026-11-29-scribe-dictate-live-preview.md`. Counts only: no
transcript text is recorded here.

## Setup

- **Corpus.** Two real clips that Felipe dictated into Claude Code on 2026-12-09 with
  `--key F8 --save-clips`: clip A is 21.2 s, clip B is 27.9 s. They are private, under
  `recordings/dictate-clips/` (gitignored).
- **Tool.** New offline replay, `python -m scribe.dictate_replay <wav>`. It drives the
  real `Session` in simulated real time:
  - the clip is fed at 1×;
  - each preview tick fires `interval` after the previous pass ended, as `Session._run`
    does, and each pass costs its real measured engine time;
  - release happens at the end of the clip, and a pass that lands after release is
    discarded;
  - a fake sink records the rewrite ops.
- **Policies.** The rules that turn hypotheses into shown words are scored on the
  recorded pass sequence. Every policy therefore sees the same passes.
- **Final-pass reference.** Final word-error rate (WER) is measured against
  `large-v3` beam 5. That is a stronger model, not ground truth.
- **Load caveat.** The machine was shared with other heavy processes, with 1-minute
  load averages from 5 to 19 on 8 threads. Absolute pass and final times are noisy,
  so compare only within one batch. Word-count metrics barely depend on timing.

Per-policy metrics:
- **first word**: simulated seconds from key press to the first shown word.
- **shown@release**: shown words at release / words in the final.
- **freeze**: the longest stretch with no growth in shown words, release included.
- **preview WER**: word errors of the shown words against the same-length prefix of
  the final, which is how wrong the preview looked before the rewrite.

## Diagnosis

### 1. The freeze is the calm rule meeting a re-worded shown word (clip A)

Live calm mode (`next_preview`) grows only if the stable words of the last two
passes *start with* the shown words. `tiny` re-decodes the whole buffer each pass
and keeps changing one early word:

- With baseline `tiny` (3 runs), the pass contradicts a shown word at index 2
  (occasionally 4–6) in 5–8 of 8–11 passes. Field `shown_diff`, for example
  `[–, –, –, 4, 2, 2, 2, 2, 2]`.
- That word is also where `tiny` disagrees with the final (`diff_final` = 2 in most
  passes). It is a misrecognition that flips between two readings.
- From the first contradiction on, the head check fails on every pass, so the shown
  count stays at 3–9 of 42 for 11–15 s.

### 2. Clip B never agrees at word 0

- In every preview pass of clip B, the hypothesis differs from the final at word 0
  (`diff_final` = 0, 3 runs × 7–14 passes).
- Consecutive passes disagree at word 0 or 1 until about 10–17 s in (`first_diff`).
- Calm mode needs two passes to agree from the first word, so it shows nothing for
  10–26 s. In one run it showed nothing at all.
- `base` as the preview model also diverges at word 0–1 on this opening. The opening
  itself is hard audio, not only a `tiny` weakness.

### 3. Temperature fallback makes passes slow and random

faster-whisper re-decodes a segment at temperatures 0.2…1.0 when the log-probability
or compression check fails.

- On clip B, 3–5 preview passes per run used fallback (segment `temperature` > 0).
- Under contention, max pass times were 6–30 s, against about 1 s for a
  `temperature=0` pass on the same audio.
- Fallback passes are sampled, so they also add random word flips.
- Turning fallback off alone is unsafe: `tiny` at `temperature=0` produced repetition
  loops on clip B. Holdback-style policies then showed 108–176 words for a 54-word
  final.

### 4. First text is late because calm needs two agreeing passes

The earliest possible first word is about 2 × (interval + pass), which is 2.6–4.5 s.
It is later still when the first words flip (clip B). Showing the latest pass at
once (holdback-1) brings the first word to 2.3–2.8 s on clip A.

### 5. Final latency and accuracy (offline; load about 10)

| final config | clip A s (median of 3) | clip A WER | clip B s | clip B WER |
|---|---|---|---|---|
| `base` b5, serve's exact path (today) | 4.41 | 0.190 | 2.81 | 0.293 |
| `base` b5, in-memory | 3.97 | 0.190 | 2.67 | 0.293 |
| `base` b2 | 3.64 | 0.190 | 2.36 | 0.328 |
| `base` b1 | 1.95 | 0.310 | 3.75 | 0.293 |
| `base` b5, `temperature=0` | 4.58 | 0.190 | 2.72 | 0.293 |
| `base` b5 + product-name prompt | 2.80 | 0.095 | 4.82 | 0.328–0.362 |
| `base` b5 + prompt with the misheard words (leaky) | 3.04 | 0.143 | 3.09 | 0.224 |
| `small` b5 (one batch, load 15) | 28.0 | 0.214 | 20.4 | 0.207 |
| `small` b1 (one batch, load 15) | 6.97 | 0.167 | 7.31 | 0.207 |

- Final latency scales with clip length and CPU contention. The live 5.9–7.5 s
  matches the busier batches: the same clip A took 11.2 s at load 15.
- No final option is better on both clips at once:
  - beam 1 is faster on A but less accurate, and slower on B because of fallback;
  - a product-name prompt helps A but hurts B;
  - the leaky prompt's gain is partly test leakage: it names the words already known
    to be misheard.

## Options measured (preview, interval 0.8 s, `tiny` unless noted; 2–8 runs per row across batches)

Ranges are over runs. A = 42-word final, B = 54-word final.

| option | A first word | A shown@release | A freeze | B first word | B shown@release | B freeze | preview WER |
|---|---|---|---|---|---|---|---|
| **today**: calm, fallback on | 3.9–8.2 s | 3–16 | 9–15 s | 10–26 s or none | 0–8 | 15–28 s | A 0.0–0.6, B 1.0 |
| tail (agree only after the shown words) | 3.9–8.2 | 3–17 | 6–13 | 10–18 | 1–11 | 15–18 | similar |
| calm + prefix forcing (shown text fed as decoder `prefix`) | 3.8–5.1 | 7–42 | 4–11 | 12–20 or none | 0–51 | 12–28 | A 0.41–0.57 |
| agree-2-of-3 + prefix forcing | 3.8–4.5 | 19–42 | 4–8 | 13–14 or none | 0–10 | 13–28 | A 0.46–0.50 |
| **agree-2-of-3 + prefix + `temperature=0` + runaway guard** | 4.3–6.2 | 16–41 | 4–8 | 9–12 | 9–32 | 9–12 | A 0.43–0.54, B 0.53–1.0 |
| holdback-1 (latest pass minus 1 word, no agreement) | 2.3–4.2 | 17–44 | 3–10 | 4.3–9.3 | 4–57 | 5–18 | 0.4–0.75 |
| `base` preview + prefix, calm | 5.4–7.1 | 10–27 | 5–8 | 9–25 or none | 0–38 | 9–28 | A 0.0–0.24 |
| interval 0.4 (calm, 2 runs) | 3.1–3.3 | 4–5 | 13–17 | 16–26 | 5–29 | 16–26 | — |

Notes:
- **Prefix forcing.** With the shown text forced as the decoder prefix, no pass ever
  contradicted a shown word (`shown_diff` empty in every pass of every
  prefix-forcing run). That removes the clip-A mechanism by construction.
- **Runaway guard.** It drops a pass whose word count exceeds 4.5 words per second of
  audio. It dropped 1 pass in 12 runs, and no repetition loop got through.
- **Holdback-1** is the only option that looks "seamless": 85–100 % of the words are
  shown at release. But about half the shown words are wrong (preview WER 0.4–0.75)
  and most get rewritten at release (190–305 backspaces per clip). This is the
  revision-style preview the spec lists as out of scope.
- **`base` as the preview model** is the most accurate preview (preview WER near 0 on
  A), but its passes take 2–5 s under load, so it grows in large, late steps.
- **A shorter interval** does not help: the passes themselves are the bottleneck, and
  calm still freezes.

## Recommendation

1. Preview decode:
   - **Prefix forcing.** Pass the shown text as `prefix`.
   - **`temperature=0`.** No fallback.
   - **Runaway guard.** Drop a pass with more than 4.5 words/s.

   Keep `tiny` at 0.8 s. This removes the freeze mechanism (1) and the slow random
   passes (3).
2. **Policy: agree-2-of-3** instead of last-2 agreement, so one flipped pass no
   longer blocks growth.

   Measured against today: clip A shows a median of 21/42 words at release instead of
   about 5, with the longest freeze 4–8 s instead of 9–15 s. Clip B shows its first
   word at 9–12 s instead of 10–18 s or never.
3. **Final: unchanged.** Keep `base` b5 through serve's path, for parity. No measured
   option wins on both clips. Revisit a vocabulary prompt with more clips.
4. **Owner decision: revision-style live text.** Even the recommended calm
   combination is not "seamless" on hard openings (clip B). Getting there means
   showing the latest pass and rewriting it in place while speaking (holdback-1:
   first word in about 2.5 s, 85–100 % of words visible), with visible corrections.
   The spec currently forbids changing shown words before release.

Limits: two clips, one speaker, a busy machine. More clips (`--save-clips`) should
re-run through the harness before widening any change.

## Follow-up (same day): live rewrite implemented (tune-2)

Felipe chose live rewrite over calm mode (spec amendment 2026-12-09). It is now the
default preview, `--preview-mode revise`.

**Rule.**
- Show the latest pass minus its last word (holdback 1).
- Only the last 3 shown words may change while speaking (`REVISE_WINDOW`); older
  words wait for the final.
- A pass that is a repetition loop is dropped: more than 4.5 words/s, or a zlib
  compression ratio above 2.4 (Whisper's own threshold).

**Decode.**
- `tiny` greedy at temperature 0, with a single 0.5 re-decode triggered only by the
  loop signal (`log_prob_threshold=None`).
- Calm mode stays as `--preview-mode calm`. It is the old function, so keeping it
  costs nothing.

### Choosing the rule (low load 1.7–6, `tiny` temperature 0, 3 runs per clip, policies scored on the same passes)

| rule | A first word | A shown@release | A longest freeze | A preview backspaces | B first word | B shown@release | B preview backspaces |
|---|---|---|---|---|---|---|---|
| unbounded revise | 2.0–2.1 s | 42–44/42 | 2.5–2.6 s | 848–1097 | 4.0–4.3 s | 55–61/54 | 1255–1574 |
| revise, skip shrinking passes | 2.0–2.1 | 42–44 | 2.5–2.6 | 833–946 | 4.0–4.3 | 58–61 | 629–1134 |
| revise only after 2 passes agree | 2.0–2.1 | 22–42 | 8.0–9.0 | 51–115 | 4.0–4.3 | 39–58 | 69–128 |
| window 6 | 2.0–2.1 | 42–44 | 2.5–2.6 | 222–300 | 4.0–4.3 | 55–61 | 245–313 |
| **window 3 (chosen)** | 2.0–2.1 | 42–44 | 2.5–2.6 | 111–137 | 4.0–4.3 | 58–61 | 111–146 |

- **Window 3** keeps the first-word time and visibility of unbounded revision, with
  about 10× fewer erased characters. Each pass erases at most the last 3 shown words (it may type more).
- **Two-pass confirmation** brings the freeze back (8–9 s on A).
- **Prefix forcing** is not used: it pins the shown words and so defeats revision.
- **Decode.** Temperature 0 cut the mean pass from 1.5–2.0 s to 0.5–0.8 s on clip B
  (pre-tune-2 fallback: 1.5–2.0 s).
- **Loop guard.** Plain temperature 0 let `tiny` loop: 85 words in 21 s (4.05
  words/s, under the rate limit) with compression ratio 5.75. Normal passes stayed at
  or below 1.62, which led to the compression-ratio guard.
- **Narrow fallback.** Dropping alone left freezes of up to 14.6 s: `tiny` kept
  looping on the same buffer. The loop-only re-decode at 0.5 cut drops to 0–1 per
  clip (from 1–6) and clip B's longest freeze to 6.0–7.4 s (from 7.3–14.6 s), at the
  same pass cost.

### Before / after (replay CLI, 3 runs per clip; load 3.7–8)

`before` = `--fallback --preview-mode calm` (the code before tune-2). `after` = the defaults.

| | A before | A after | B before | B after |
|---|---|---|---|---|
| first word | 3.2–3.3 s | 2.0–2.1 s | 8.4–20.1 s | 4.0–4.4 s |
| shown@release | 4–5 / 42 | 40–44 / 42 | 4–6 / 54 | 52–60 / 54 |
| longest freeze | 14.2–15.4 s | 2.5–3.4 s | 14.4–20.1 s | 5.0–6.5 s |
| preview backspaces (while speaking) | 0 | 111–149 | 0 | 104–156 |
| passes that erased anything | 0 | 11–12 of 15 | 0 | 8–11 of 13–15 |
| release-rewrite backspaces | 11–17 | 183–212 | 20–32 | 259–294 |
| final latency (inference) | 1.9–2.1 s | 1.9–2.1 s | 1.4–11.2 s | 2.4–4.1 s |
| est. typing time of the release rewrite* | 3.4–3.6 s | 6.0–7.3 s | 4.6–5.1 s | 8.8–9.3 s |
| mean preview pass | 0.5–0.6 s | 0.4–0.5 s | 1.7–1.9 s | 0.8–1.1 s |

\* `dotool_seconds` summed over the release rewrite's chunks: pinned key timing plus
30 ms slack per chunk. This row comes from a separate 2-run batch at load 3.6–11.

**Remaining gaps**
- **Release rewrite.** It is now most of the line. `tiny` already differs from the
  final in early words, and a character-prefix diff erases everything after the
  first difference. The release rewrite therefore types for roughly 3–4 s longer
  than before. A word-level edit would need cursor keys, which the slice-2 safety
  model does not allow.
- **Clip B's first word** is at about 4 s, above the amendment's "≤ ~3 s". The
  first speech pass only runs at about 2.4 s of audio, and the hard opening yields
  1–2 words, which holdback hides.

Both are left for Felipe's live check; the tuning knobs are listed in the relay
result.

## Settle mode — parked (tune-3; removed from the code in tune-fix-2)

**Status.** Owner decision (Felipe, 2026-12-09): the live rewrite ships alone.
`--settle` was removed from the code, the CLI, the replay and the README. The
removed code is kept outside the repo as a patch,
`~/.claude/research/relay/dictate-settle-parked.patch`. The rebuild will be its own
slice, on the community commit-and-tail design: lock words that two passes agree
on (LocalAgreement-2 on `base`), and run the final only on the unsettled tail with
overlap reconciliation. See `2026-12-09-dictation-survey-streaming-algorithms.md`.

**Known defects to solve in the rebuild** (review round 2; all in parked code):
- **R2-B (medium).** The tail final can drop the last words. A tail under 0.5 s,
  or a tail whose average RMS (including the pause before it) is under 0.005,
  returned the settled text without decoding the tail. An empty or echoing tail
  decode was accepted, with no fallback to the whole-clip final. Reviewers
  reproduced it with synthetic audio, and one real clip gave 38 words instead of
  53.
- **R2-C (medium).** The cut point pads 50 ms past the last word, into the next
  word, with no overlap reconciliation. The survey's design decodes the tail from
  about 0.5 s before the cut and removes the overlapping n-grams.
- **R2-D.** The replay started settle passes on stale audio: no audio was fed while
  a pass or its typing ran.
- **Lows:**
  - release latency waits for a whole in-flight settle pass, which is unbounded
    under load (5–25 s at load 8–10);
  - a second copy of the final model is loaded (memory; an earlyoom kill was seen
    with `--reference-model large-v3`);
  - a stale `_prev_hyp` after a commit;
  - the settled head is typed late after a commit;
  - the cut is not clamped to the chunk end;
  - the tail-final fallback branches were not pinned by tests.

The design, the measurements and the reasons below are kept as tune-3 left them.

### The release rewrite and settling the head (tune-3)

**Live feedback (clips 3–4).** The live rewrite feels good while speaking, but on
release "it deletes everything and retypes the whole phrase". The corpus is now 7
clips (15.5–32.1 s). Four were recorded with a much higher noise floor: frame-RMS
10th percentile of 0.011–0.023, against 0.002 before.

### Why the whole line is rewritten

- `tiny` differs from the `base` final early in the line, and the character-prefix
  rewrite erases everything after the first difference.
- Today's release rewrite erases a median of **100 %** of the shown characters
  (92–100 %, 14 runs).

### Parity and settling are incompatible

- `base` decoded on the audio up to a pause rarely matches the start of `base` on
  the whole clip: often under 20 % of characters agree, at 33 pause points over
  3 clips. Context from later audio changes early words, casing and punctuation.
- Any settled head is therefore rewritten again by an exact whole-clip final. The
  options that keep parity confirm this:

| option (7 clips × 2 runs) | release back / shown chars (median) | first word | final latency | est. release typing | final WER vs `large-v3` (median) |
|---|---|---|---|---|---|
| today (live rewrite) | 100 % | 2.2 s | 2.9 s | 7.2 s | 0.208 |
| `base` preview | 99 % | 3.0 s | 2.6 s | 6.5 s | 0.208 |
| settle, final on whole clip (parity) | 99 % | 2.2 s | 2.4 s | 6.6 s | 0.208 |
| settle, final on tail only | 52 % | 2.6 s | 1.2 s | 2.9 s | 0.276 |

### Settle by `base`'s own segments, final on the tail

- **Pause detection.** Energy-based pause detection finds no pauses at all in the 4
  noisy clips. The settle pass uses `base`'s own segment boundaries instead.
- **Settle pass.** In the background, `base` (final settings, settled text as
  `initial_prompt`) decodes the unsettled audio. Every segment except the last is
  committed.
- **Previews and final.** Previews (`tiny`) decode only the audio after the settled
  point. The final decodes only the remaining tail, after the settled text.
- **Parity bends.** The text is no longer byte-equal to `scribe serve`.

Variants (7 clips × 2 runs, load 3.5–6.1):

| variant | release back / shown (median, p75) | final latency | est. release typing | WER median (mean) | whole-clip final WER |
|---|---|---|---|---|---|
| cut at segment end, settle from 4 s every 2 s | 50 %, 68 % | 1.8 s | 2.8 s | 0.226 (0.249) | 0.208 (0.205) |
| cut after last word (word timestamps) | 52 %, 98 % | 2.0 s | 2.8 s | 0.231 (0.219) | |
| + commit last segment after a ≥ 1 s pause | 43 %, 89 % | 1.9 s | 3.0 s | 0.270 (0.250) | |
| **+ settle from 2.5 s every 1.5 s (implemented)** | **40 %, 47 %** | **1.6 s** | **2.8 s** | **0.244 (0.250)** | |

Further measurements:
- First word stays at 2.1–2.3 s, and 94–98 % of the final's words are visible at
  release.
- Rewriting while speaking grows: preview backspaces go from a median of 94 to
  about 255 per clip. Settled heads replace `tiny`'s text mid-utterance.
- Each settle pass costs about 1.3–1.6 s.
- Per clip, WER moves both ways: clip A improves, 0.12–0.17 against 0.19; others
  get worse by up to +0.1–0.3 in single runs. Results vary between runs because
  settle points depend on timing.

### Outcome

The ≤ 25 % target is **not** met. The release rewrite drops from about 100 % to a
median of about 40 % of the line, and time-to-final text (latency + typing) drops
from about 10 s to about 4.4 s. The cost:
- final WER +0.04 median;
- no `scribe serve` parity;
- more visible settling while speaking;
- CPU contention between the background `base` pass and `tiny` previews, which the
  replay does not model.

It shipped behind `--settle tail` (default `off`) for Felipe's live A/B, and was
then parked (see the status above).

**Implementation check.** The shipped code was run through the replay CLI, 1 run per
clip in one batch, load 1.6–4.3: `--settle off` against `--settle tail`.
- Release back over shown characters: median 100 % (range 92–100 %) against 23 %
  (range 0–91 %).
- Estimated release typing: 6.8 s against 1.9 s.
- Final latency: 1.6 s against 2.5 s. The tail final first waits for an in-flight
  settle pass.
- Time to final text: about 8.4 s against about 4.4 s.
- First word: 2.15 s in both.
- With `off`, all 7 final digests equal the live logs' digests (parity).

**Not tried:**
- word-level editing at release (needs cursor keys; outside the slice-2 safety
  model);
- a stronger settle model (`small`, about 5× the cost).

## Follow-up 3 (same day): review fixes, re-measured (tune-fix-1)

Round-1 review of the live rewrite found two problems, which are now fixed:
- **The replay was optimistic.** It never charged the time it takes to type a
  preview. Live, `Typer.send` sleeps `dotool_seconds` per chunk on the ticker
  thread, so the next pass starts later; a release in the middle of typing cancels
  the remaining chunks.
- **The replay skipped the typing guards.** It ran without the keymap's character
  set and folds. It now uses `us+intl` by default (`--keymap`).

The revision window also joined new words to the frozen head by word index, which
duplicated or dropped words. It now joins by content:
- it anchors on the frozen head's last words or the window's first words;
- a pass that is empty or shorter than what is shown changes nothing;
- a pass with no anchor keeps what is shown, unless the previous pass had no
  anchor either. Then the opening words were wrong, and the preview re-syncs to
  the latest pass, but only if that erases at most 40 characters. One unbounded
  re-sync typed for about 5 s mid-speech in the replay.

### Re-measured (7 clips × 2 runs, preview typing charged, `us+intl`; load 3–5)

| | calm (pre-tune-2) | live rewrite (default) |
|---|---|---|
| first word, median (range) | 6.4 s (3.2–11.0) | **2.1 s** (2.0–4.1) |
| words visible at release / final, median (range) | 15 % (9–71) | **97 %** (55–111) |
| release back / shown chars, median | 100 % | 100 % |
| preview backspaces while speaking, median | 0 | 38 |
| final latency, median | 1.9 s | 1.6 s |
| est. release typing, median | 3.8 s | 6.3 s |
| dropped (runaway) passes, all runs | 0 | 0 |

The same batch with the parked `--settle tail` gave:
- first word 2.1 s (2.1–4.2);
- 80 % of words visible (57–100);
- release back over shown characters 43 % (0–88);
- 116 preview backspaces;
- final latency 1.4 s;
- release typing 3.1 s.

**First word per clip** (live rewrite, both runs):

| clip | first word |
|---|---|
| A | 2.0 / 2.0 s |
| B | 3.9 / 4.1 s |
| 122625 | 2.1 / 2.1 s |
| 122719 | 2.0 / 2.0 s |
| 122808 | 3.7 / 3.7 s |
| 122843 | 3.7 / 3.8 s |
| 122949 | 2.1 / 2.1 s |

Three of the seven clips are above the amendment's "≤ ~3 s". In each, the first
words only appear in the second speech-gated pass. Not tuned further; the owner
decides on the criterion.

**Known limit, by design.** The runaway guard also drops emphatic repetition, for
example "very very very … good" (compression ratio about 2.7). The preview waits
for a longer pass, and the final is unaffected.

## Follow-up 4 (same day): split, and the far-anchor fix (tune-fix-2)

**Scope.** Owner decision: the live rewrite ships alone, and settle mode is parked
(see "Settle mode — parked" above).

**Review round 2, R2-A.** The content join still accepted an anchor far from where
it belonged. A unique word near the start of the pass could anchor a merged word
(two words read as one) seven words early, duplicating a whole run; the review saw
70 words shown for a 36-word final on clip 122808. Fix:
- An anchor must sit within `REVISE_WINDOW` (3) words of the frozen head's end.
- Window anchors may use any 2–3-word run of the window, not only its first words.
- Once the pass covers only the last 29 s (it is shorter than the frozen head),
  only multi-word anchors count, nearest to the end. Superseded in follow-up 5:
  that word-count test froze the preview just past 29 s.

**Review round 2, R2-E.** The replay's per-policy scores now apply the same typing
form as the Session: fold, untypable words hidden, passes after release dropped.
The transform is shared code (`preview_typing_form`). The scores are still
fixed-pass estimates: a policy that types more would delay later passes live. The
Session's own counts are authoritative.

### Re-measured: default (revise) against `--preview-mode calm` (7 clips × 2 runs, typing charged, `us+intl`; load 2.7–7)

| | calm | live rewrite (default) |
|---|---|---|
| first word, median (range) | 5.3 s (3.2–9.9) | **2.2 s** (2.0–4.3) |
| words visible at release / final, median (range) | 16 % (9–71) | **95 %** (71–109) |
| release back / shown chars, median | 100 % | 100 % |
| preview backspaces while speaking, median | 0 | 39 |
| final latency, median | 2.4 s | 1.8 s |
| est. release typing, median | 3.8 s | 6.8 s |
| dropped (runaway) passes, all runs | 0 | 1 |

- Both modes use today's preview decode: temperature 0, with the loop-only
  re-decode.
- Final digests are equal across the two modes in every run, so the final keeps
  `scribe serve` parity.
- Clip 122808 shows 38/36 and 33/36 words at release.

**First word per clip** (revise, both runs):

| clip | first word |
|---|---|
| A | 2.1 / 2.0 s |
| B | 4.0 / 4.3 s |
| 122625 | 2.1 / 2.1 s |
| 122719 | 2.1 / 2.1 s |
| 122808 | 3.9 / 3.7 s |
| 122843 | 3.7 / 3.8 s |
| 122949 | 2.2 / 2.3 s |

The same 3 of 7 clips are above "≤ ~3 s"; the owner decides on the criterion.

## Follow-up 5 (same day): the slide signal and scored typing (tune-fix-3)

**Review round 3, N1.** The R2-A distance bound froze the preview about 1.5 s past
the 29 s mark.
- **Cause.** Once the window slides, the pass loses words at the front, so its join
  with the shown text moves left of `head`. The slide was inferred only when the
  pass had fewer words than the frozen head, which steady speech never reaches, so
  the bound rejected the true join.
- **Evidence.** In the reviewers' synthetic Session (2 words/s, 1.4 s ticks), the
  preview was stuck at 57 words from 29.4 s to 45 s. Across many synthetic
  utterances it froze in 40–120 of 300.
- **Fix.** `Session.tick` now passes `slid` from the audio: the 29 s window no longer
  starts at the start of the utterance. When slid, the join is expected near the
  end of the pass and accepted between `PREVIEW_MAX_NEW_WORDS` (10) words before
  and 3 after, with 2–3-word anchors only. R2-A's protection holds in both modes.
- **Pinned by:**
  - the glm minimal repro (57 shown + a slid 56-word pass now grows to 59);
  - a Session-level test with steady speech to 45 s (still growing after 31 s);
  - R2-A's cases with and without the slide.
- **Real audio.** Not observable: the longest corpus clip is 32.1 s.

**Review round 3, R2-E′.** The replay's per-policy scores now type each pass
chunk by chunk over time, like the Session:
- each chunk takes `dotool_seconds`;
- the next pass waits for the typing to finish;
- chunks not sent by release are cancelled, and passes after release are dropped;
- the scored policy gets the same slide signal.

For the run's own policy, the score now equals the Session exactly. In one
`revise` run over all 7 clips (load 0.8–5.9), first word, words shown at release
and characters typed matched on every clip.

## Follow-up 6 (2026-12-10): the slide flag and stalls (tune-fix-4)

**Review round 4, H1 (high, a regression from the N1 fix).** The slide flag compared
a snapshot taken *after* the pass with the window cut *before* it.
- **Effect.** Live, the capture thread feeds audio while the engine runs, so every
  pass from about 2 s on looked slid. The preview then stayed empty or dropped runs
  of words.
- **Why the tests missed it.** The tests and the replay fed audio only between
  ticks.
- **Fix.** `Session.tick` takes one snapshot, cuts the window from it and judges the
  slide on that same buffer.
- **Pinned by** Session tests whose fake engine feeds audio during the call, below
  29 s and up to 45 s. They fail on the previous code.
- **Replay.** It now feeds the clip during the simulated pass and during simulated
  typing, as the live capture thread does.

**Review round 4, M1.** Past a real slide, a tick that brought more than 10 new
words froze the preview until release, for example a stall or a slow pass. In the
reviewers' simulation, one 3–4 s stall at 33 s froze 190–269 of 300 utterances.
- **Fix.** When slid and no anchor falls inside the bound, retry the frozen head's
  last 3 words with no lower bound. The retry is used only if those words occur
  exactly once in the pass and once in the head, which keeps R2-A's protection
  against far joins that duplicate a run.
- **Pinned by:**
  - opus's 12-new-words-per-pass repro;
  - a Session test with a 4 s stall at 33 s;
  - an ambiguous-anchor refusal.

**Replay, 1 run per clip, load 6.9–7.9** (slower than earlier batches because of
the load):
- the default mode shows first word 2.3–5.2 s and 8–48 words at release;
- the policy score equals the Session on every clip;
- all final digests equal the live clips' digests.
