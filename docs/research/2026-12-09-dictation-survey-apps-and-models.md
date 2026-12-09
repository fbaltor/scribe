# dictate-survey-apps — OSS dictation apps and true-streaming CPU models (2026-12-09)

Read-only survey. Code was read from shallow clones and `gh api`; nothing was installed
or run. Line numbers refer to the HEAD snapshot of 2026-12-09 unless a SHA is in the
link. **[inferred]** = my reasoning; **[unchecked]** = not verified in code or docs.
Detailed working notes (more citations) are in the scratchpad:
`/tmp/claude-1000/s/908782358522/scratchpad/survey/{apps-linux,apps-xplat,models}.md`.

Headline: **no surveyed tool lets a different, later model rewrite text it already
typed.** Tools that type live text into the target app either type only stable text
and never revise it (voxtype default, hyprwhspr, RealtimeSTT stabilizer, WhisperLive),
or use the same decoder stream for partial and final, so changes stay at the tail
(nerd-dictation/Vosk). Everyone else shows live text outside the field (overlay or
window) or as input-method **preedit**, and inserts only the final. scribe's
`tiny`-preview → `base`-final swap is the structural cause of problem (1).

## 1. Ranked shortlist — ideas to borrow

### 1. Commit per pause-delimited segment; decode during speech
- **Mechanism.** Cut the utterance at VAD pauses. When a segment closes, decode it
  once with the final model while the user keeps talking, then freeze it. Only the
  current open segment is previewed and revisable. On release, decode only the last
  open segment.
- **Evidence.**
  - voice-hold: Silero VAD with `min_silence_s=0.25`, `max_speech_s=6.0`. Each closed
    segment is committed; the open segment is re-decoded every ~0.8 s
    ([service.py:171](https://github.com/d101c/voice-hold/blob/HEAD/engine/src/voice_hold_engine/service.py#L171),
    [segmenter.py:1-46](https://github.com/d101c/voice-hold/blob/HEAD/engine/src/voice_hold_engine/segmenter.py),
    [README "How it works"](https://github.com/d101c/voice-hold/blob/HEAD/README.md)).
  - WhisperLive: commits all segments but the last and advances the audio offset, so
    committed audio is never decoded again. Repeated identical output is
    force-committed after 10 repeats
    ([base.py:590-680, 64-67](https://github.com/collabora/WhisperLive/blob/209fc24911/whisper_live/backend/base.py#L590-L680)).
  - voxtype "eager processing": ~5 s chunks cut at the quietest point in the last
    1.5 s, no overlap, transcribed in parallel while recording. Overlap with word
    dedupe was tried and dropped
    ([eager.rs:1-17](https://github.com/peteonrails/voxtype/blob/2b5eca0940/src/eager.rs#L1-L17)).
  - Handy: VAD-cut chunks are decoded once their cut is certain
    ([chunking.rs:1-37](https://github.com/cjpais/Handy/blob/bd77b22ee3/src-tauri/src/audio_toolkit/chunking.rs#L1-L37)).
  - nerd-dictation `--continuous`: resets the diff base after each Vosk final, so
    finished utterances are never backspaced
    ([nerd-dictation:1053-1057](https://github.com/ideasman42/nerd-dictation/blob/HEAD/nerd-dictation#L1053-L1057)).
  - None of these publish before/after latency numbers.
- **Fit.**
  - faster-whisper already bundles Silero VAD.
  - The final model's correction lands segment by segment *while speaking*, bounded
    to one segment, instead of as one whole-line erase at release. This attacks
    problems (1) and (3) together.
  - Release latency becomes the decode of the last ~1–6 s segment, not the whole
    20–30 s clip. The floor is still ~1 s for `base`, because whisper pads input to
    30 s (2026-11-29 bench).
  - Cost: per-segment decodes lose cross-segment context, which can hurt accuracy
    [inferred]. Buzz feeds the previous text as `initial_prompt` to recover some of it
    ([recording_transcriber.py:112-145](https://github.com/chidiwilliams/buzz/blob/1100963944/buzz/transcriber/recording_transcriber.py#L112-L145)).
  - CPU contention: the `base` segment decode competes with the `tiny` preview loop on
    4C/8T [inferred]. Needs a scheduling rule, for example pausing the preview while
    a segment final runs.
  - dictate-survey-algo covers the commit-policy details.
- **Effort.** Medium: segmenter, per-segment state in `Session`, replay harness
  scoring. Fits the existing backspace-only sink.

### 2. Bound the release rewrite: the final may only replace the uncommitted tail
- **Mechanism.**
  - voxtype `revision_mode`: on disagreement, backspace only the wrong suffix,
    character-exact. Words more than `REVISION_LAG_WORDS = 4` behind the end are
    frozen. Backspaces are clamped to `min(backspace, partial_chars, typed_chars)`
    ([sliding_window.rs:733-785, 133](https://github.com/peteonrails/voxtype/blob/HEAD/src/transcribe/sliding_window.rs#L733-L785);
    [output/streaming.rs:406-460](https://github.com/peteonrails/voxtype/blob/HEAD/src/output/streaming.rs#L406-L460)).
  - voxtype's final flush appends only the new tail; a final that disagrees with
    typed text is ignored
    ([sliding_window.rs:789-835](https://github.com/peteonrails/voxtype/blob/HEAD/src/transcribe/sliding_window.rs#L789-L835)).
  - hyprwhspr aligns the final by **word count** and types only `final_words[typed:]`
    ([live_typing.py:57-65](https://github.com/goodroot/hyprwhspr/blob/HEAD/lib/src/live_typing.py)).
  - RealtimeSTT checks `final.startswith(stable)`, appends the suffix, and otherwise
    flags `stable-prefix-mismatch` without revising
    ([realtime_text_stabilizer.py:581-636](https://github.com/KoljaB/RealtimeSTT/blob/master/RealtimeSTT/core/realtime_text_stabilizer.py)).
  - voxtype compares words ignoring case and trailing `.,!?;:`
    ([sliding_window.rs:845-851](https://github.com/peteonrails/voxtype/blob/HEAD/src/transcribe/sliding_window.rs#L845-L851)),
    so punctuation and case flips do not trigger erases.
- **Evidence.** These are design choices with no published numbers. voxtype
  documents its default-mode stall: one flickering phrase held commits for 18+ s
  ([sliding_window.rs:31-45](https://github.com/peteonrails/voxtype/blob/HEAD/src/transcribe/sliding_window.rs#L31-L45)).
- **Fit.**
  - scribe already bounds rewrites while speaking (`REVISE_WINDOW=3`), but the release
    rewrite is unbounded.
  - Bounding it alone trades accuracy away: the preview's frozen words have WER
    0.4–0.75 (2026-12-09 doc), so the final's corrections would be lost.
  - It only becomes good once the frozen text is good. Pair it with idea 1 (frozen
    text comes from the final model) or idea 4 (frozen text comes from a better
    streaming model).
  - Word-level, case- and punctuation-insensitive comparison is a cheap standalone
    win: fewer spurious erases when only a comma or capital differs [inferred; the
    count is not measured on scribe clips; replay can measure it].
- **Effort.** Low.

### 3. Insert the final by clipboard paste, not keystrokes
- **Mechanism.** Write the text to the clipboard, press a paste chord, restore the
  clipboard.
  - Handy (Linux default): writes both CLIPBOARD and PRIMARY, presses Shift+Insert so
    terminals work, then restores
    ([README:170](https://github.com/cjpais/Handy/blob/bd77b22ee3/README.md#L170),
    [clipboard.rs:63-170](https://github.com/cjpais/Handy/blob/bd77b22ee3/src-tauri/src/clipboard.rs#L63-L170)).
  - OpenWhispr skips the restore if the clipboard changed in the meantime
    ([clipboard.js:956-1008](https://github.com/OpenWhispr/openwhispr/blob/fc8a5f3f44/src/helpers/clipboard.js#L956-L1008)).
  - Known race: a fixed restore delay can paste the *old* clipboard (Handy #502).
    Handy's "Reliable Paste" waits for a clipboard-read receipt, but only on
    macOS/Windows
    ([paste_tx/mod.rs:1-65](https://github.com/cjpais/Handy/blob/bd77b22ee3/src-tauri/src/paste_tx/mod.rs#L1-L65)).
  - Whispering never restores, by design
    ([paste.rs:1-12](https://github.com/EpicenterHQ/epicenter/blob/39169a32e0/apps/whispering/src-tauri/src/paste.rs#L1-L12)).
- **Evidence.** scribe's own replay estimated 6.0–9.3 s of dotool *typing* time for
  the release rewrite (2026-12-09 doc). A paste of the retyped suffix is near-instant
  [inferred]. Backspaces stay keystrokes.
- **Fit.**
  - Works on GNOME Wayland (`wl-copy` + dotool Shift+Insert) [inferred; not tested].
  - Keeps the backspace-only safety model, since paste only inserts.
  - Clipboard clobber and the restore race are the risks.
- **Effort.** Low. Directly cuts the perceived part of problem (3).

### 4. True-streaming model for the preview, reused as the final: Nemotron 3.5 streaming via sherpa-onnx
- **Mechanism.** Cache-aware FastConformer + RNN-T: each audio chunk is encoded once
  and tokens are emitted monotonically. Partials therefore mostly append [stability
  inferred from the transducer design]. If the streaming transcript is good enough,
  it *is* the final: no release decode and no release rewrite.
- **Evidence.**
  - `nvidia/nemotron-3.5-asr-streaming-0.6b` (2026-06): 40 locales including pt-BR
    and en, built-in punctuation and case. FLEURS WER at 1120/560/160 ms chunks: pt
    5.48/5.65/6.10, en 7.91/7.99/8.88. License OpenMDW-1.1
    ([model card](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)).
  - The Handy benchmark measures pt 8.52 / en 7.90 at 10.6× real time on a Ryzen
    4750U, against whisper-base pt 13.91 / en 9.88
    ([models.handy.computer/languages/pt](https://models.handy.computer/languages/pt)).
  - sherpa-onnx ships int8 560 ms / 160 ms variants. The encoder is 627 MB; the
    language is set per stream (`pt`, `en`) or `auto`
    ([sherpa nemotron page](https://k2-fsa.github.io/sherpa/onnx/nemo/nemotron-streaming.html)).
  - Microsoft paper, English Nemotron-0.6B streaming on EPYC CPU: streaming WER ≈
    offline WER (batch-to-stream factor 1.03); ONNX int8 RTFx 7.25
    ([arXiv 2604.14493](https://arxiv.org/html/2604.14493v2)).
- **Fit.**
  - pip `sherpa-onnx` 2.0.4 has wheels for CPython 3.7–3.15, so the py3.9 floor is
    fine ([PyPI](https://pypi.org/project/sherpa-onnx/)).
  - CPU speed on the i7-8565U is unmeasured. Estimated RTF ~0.2–0.4 on 4 threads
    [inferred from a 1-thread RTF of 0.16 for the EN sibling and the 4750U numbers].
  - Hotword support for NeMo transducers in sherpa is [unchecked].
  - New dependency, ~650 MB model.
- **Effort.** Medium-high. Needs a bench on Felipe's clips first.
- **Alternatives.**
  - EN-only: `nemotron-speech-streaming-en-0.6b` (en 6.43) or Moonshine v2 streaming
    small. Neither covers pt.
  - Vosk small-pt: true streaming but pt CV WER 32.6
    ([vosk models](https://alphacephei.com/vosk/models)). Fallback only.

### 5. Better final model: Parakeet-TDT-0.6B-v3 int8 (sherpa-onnx offline)
- **Evidence.**
  - FLEURS pt 4.96 / en 4.83 at 13.7× real time on the 4750U, against whisper-base
    13.91 / 9.88 at 19.3×
    ([handy benchmark](https://models.handy.computer/languages/pt);
    [model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), CC-BY-4.0).
  - The card notes its pt training data is mostly European Portuguese.
- **Fit.**
  - Greedy TDT against today's beam-5 `base`. Latency is expected to be similar to
    today's 3–7 s, at roughly a third of the WER [inferred, not measured].
  - Combines with idea 1: per-segment Parakeet finals.
  - voice-hold already runs Parakeet + Silero on CPU through sherpa-onnx, which shows
    the pipeline exists.
  - onnx-asr needs Python ≥3.10; sherpa-onnx does not.
- **Effort.** Medium.

### 6. Show the preview as IM preedit (GNOME Shell extension), commit the final
- **Mechanism.** The extension calls
  `Main.inputMethod.set_preedit_text(text, len, len, Clutter.PreeditResetMode.CLEAR)`
  for live text, then `Main.inputMethod.commit(final)`.
  - The text shows underlined, uncommitted, in the focused field, and is replaced in
    place: no uinput, no backspaces.
  - Mutter clears preedit on focus-out
    ([gnome-shell inputMethod.js](https://gitlab.gnome.org/GNOME/gnome-shell/-/blob/main/js/misc/inputMethod.js)).
- **Evidence.**
  - voice-hold: same 0.8 s re-decode loop as scribe, shown as preedit. It captures
    `currentFocus` at start and refuses partial or commit once focus has moved
    ([textSink.js:15-19, 148-180](https://github.com/d101c/voice-hold/blob/HEAD/extension/textSink.js)).
  - osk-dictation found that COMMIT reset mode makes a click type the preedit, so the
    final would be typed twice; it uses CLEAR. On a window switch, its test
    cancelled within 1.3 s with nothing typed in the other window. Its faster-whisper
    base.en took 1.4–1.7 s per phrase on a Core m3
    ([DESIGN.md](https://github.com/electro-sheep/osk-dictation/blob/HEAD/DESIGN.md),
    [extension.js:281-305](https://github.com/electro-sheep/osk-dictation/blob/HEAD/extension/extension.js#L281-L305)).
  - Canonical Myna does the same through an IBus engine (`UpdatePreeditText`,
    `CommitText`) and refuses password fields. Its spec explicitly rejects
    uinput/wtype as a keystroke hazard
    ([ibus.rs:1700-1740](https://github.com/canonical/myna/blob/53809a1e83/client/myna-desktop/src/inject/ibus.rs#L1700-L1740),
    [research.md:13-50, 223-270](https://github.com/canonical/myna/blob/53809a1e83/specs/003-desktop-injection/research.md#L13-L50)).
    Gotcha: the IBus daemon drops the preedit signal unless it has the exact 4-arg
    `(vubu)` form
    ([injector.md:90-94](https://github.com/canonical/myna/blob/53809a1e83/specs/003-desktop-injection/contracts/injector.md#L80-L105)).
- **Fit.**
  - Removes problem (1)'s visible erase entirely, and makes focus safety come from
    the compositor instead of from backspace bookkeeping.
  - Does not reach XWayland apps, or Chromium/Electron without
    `--enable-wayland-ime`
    ([chirag3003 doc:164-168](https://github.com/chirag3003/dictation/blob/HEAD/docs/research/linux-desktop-integration.md#L164-L168));
    those need a dotool/paste fallback.
  - Whether Felipe's terminal (where Claude Code runs) renders preedit is
    [unchecked]. GTK/VTE terminals use a GTK IM context, so probably yes [inferred].
  - Another session commits per segment, so idea 1 still matters.
- **Effort.** High: a GJS extension + D-Bus bridge from the Python process, plus a
  per-app fallback matrix. Best long-term UX; do it after 1–5 if the type-and-erase
  look is still the complaint.

### 7. Domain words: prompt term list + post-hoc fuzzy replacement (two layers)
- **Mechanism.**
  - Engine hint: Whisper `initial_prompt` with the term list. Used by VoiceInk,
    OpenWhispr, hyprwhspr, voxtype, WhisperWriter and Whispering; sherpa hotwords for
    transducers ([docs](https://k2-fsa.github.io/sherpa/onnx/hotwords/index.html)).
  - Then replacement after recognition. Handy does fuzzy matching over 1–3-word
    n-grams with Levenshtein + Soundex
    ([text.rs:151-195](https://github.com/cjpais/Handy/blob/bd77b22ee3/src-tauri/src/audio_toolkit/text.rs#L151-L195));
    voice-hold uses phonetic keys
    ([vocab.py](https://github.com/d101c/voice-hold/blob/HEAD/engine/src/voice_hold_engine/vocab.py));
    others use exact maps (hyprwhspr `word_overrides`, voxtype, Talon list).
- **Evidence.**
  - OpenWhispr caps the prompt at 550 chars / 100 terms, and detects Whisper
    "echoing" the list back (a term repeated 3+ times, or 3+ entries in prompt order),
    then retries without the bias
    ([dictionaryPromptCap.js:54,101](https://github.com/OpenWhispr/openwhispr/blob/fc8a5f3f44/src/utils/dictionaryPromptCap.js#L54),
    [dictionaryEchoFilter.js:15-30](https://github.com/OpenWhispr/openwhispr/blob/fc8a5f3f44/src/utils/dictionaryEchoFilter.js#L15-L30)).
  - osk-dictation reports Moonshine keyterm bias alone was unreliable, so it added a
    fix-up list (DESIGN.md).
  - scribe's own result: the product-name prompt helped clip A and hurt clip B
    (2026-12-09 doc). This matches the "hint alone unreliable" pattern.
- **Fit.** Pure Python, no new dependency. Apply the replacement to the final (and
  optionally the preview). No surveyed app uses faster-whisper `hotwords`
  [unchecked whether it beats `initial_prompt`].
- **Effort.** Low.

### Also noted
- **Hold-key + typing conflict.** voxtype forces toggle mode for live typing,
  "because typing characters while the PTT key is still held clobbers libinput's
  held-key state on Hyprland/Sway/River"
  ([CONFIGURATION.md:2128](https://github.com/peteonrails/voxtype/blob/2b5eca0940/docs/CONFIGURATION.md#L2128)).
  GNOME is untested by them. Worth checking if F8 holds misbehave [unchecked on
  scribe].
- **LLM cleanup.** Always run once on the final before a single insert, never on live
  text (Handy, OpenWhispr, VoiceInk, Amical, Whispering).
- **Typing on GNOME without uinput.** Speed of Sound types through the xdg
  RemoteDesktop portal ([README](https://github.com/zugaldia/speedofsound#readme)).

## 2. Per-project notes

### Apps

| Project | License · last activity | Live text where | Final insertion | Rewrites typed text? | Focus/safety |
|---|---|---|---|---|---|
| voxtype 1.x | MIT · v1.3.2 2026-11-28, push 2026-12-07 | typed in target (agreed deltas) | wtype→dotool→ydotool→clipboard | default never; `revision_mode` ≤4 words | backspace clamp; no focus check in streaming path found |
| nerd-dictation | GPL-3.0 · commit 2025-10-10 | typed in target | xdotool/ydotool/dotool/wtype | yes, char LCP, unbounded w/o `--continuous` | none |
| Speech Note (dsnote) | MPL-2.0 · b4.9.1-1 2026-09-05, push 2026-12-08 | own window | uinput typing or paste (500 ms restore) | no | n/a |
| Handy | MIT · v0.10.3 2026-12-07 | overlay, streaming models only (off by default on Linux) | clipboard + PRIMARY, Shift+Insert, restore | no | overlay can steal focus |
| hyprwhspr | MIT · v1.59.0 2026-12-08 | OSD; typed only for append-only engines | paste per chunk | never | focus change stops typing |
| OpenWhispr | MIT · v1.12.5 2026-12-08 | preview panel | paste, guarded restore | no | — |
| WhisperWriter | GPL-3.0 · push 2024-08 (dormant) | none | typing (pynput/ydotool/dotool) | no | — |
| Buzz | MIT · v1.4.5 2026-08-23 | own window | none | n/a | — |
| Vibe | MIT · v3.4.0 2026-12-01 | own window | enigo typing | no | one-shot permit |
| Myna (Canonical) | AGPL-3.0 · v0.3.3 2026-11-19 | IBus preedit (opt-in) | IBus CommitText | no | focus lease, password refusal |
| voice-hold | GPL-2.0 · push 2026-12-01 | Shell-extension preedit | IM commit, paste fallback | no | captured focus |
| osk-dictation | no license · push 2026-10-18 | Shell-extension preedit | IM commit | no | cancel on focus-window change |
| typeless-ibus | MIT · v0.6.0 2026-07-19 | IBus preedit | commit_text | no | Esc / focus_out cancel |
| whisper-overlay | MIT · 2024-07 (stale) | layer-shell overlay | virtual-keyboard-v1 (not GNOME) | no | — |
| Talon community | MIT · push 2026-12-09 (engine closed) | none | per phrase | user "clear that" backspaces | — |

- **voxtype.**
  - Sliding-window re-decode every 0.8 s over a ≤29 s buffer, with the same defaults
    as scribe
    ([config/streaming.rs:62-73](https://github.com/peteonrails/voxtype/blob/HEAD/src/config/streaming.rs#L62-L73)).
  - Commit = word common prefix of two consecutive passes
    ([sliding_window.rs:649-676](https://github.com/peteonrails/voxtype/blob/HEAD/src/transcribe/sliding_window.rs#L649-L676)).
  - Sliding mode anchors against the last 20 emitted words and returns `None` when
    unsure (955-1046).
  - Hallucination guard list plus min RMS 0.005 (91-118).
  - Vocabulary: `initial_prompt` + replacement table + post-process command.
- **nerd-dictation.**
  - `handle_fn_wrapper` computes the char common prefix of the old and new text,
    backspaces the rest and types the new suffix
    ([1024-1058](https://github.com/ideasman42/nerd-dictation/blob/HEAD/nerd-dictation#L1024-L1058)).
  - Persistent dotool process with `keydelay 4` / `typedelay 12`
    ([223-259](https://github.com/ideasman42/nerd-dictation/blob/41f372789c/nerd-dictation#L223-L259)).
  - It works because Vosk partials and finals come from one recognizer.
- **Speech Note.**
  - Intermediate text appears only in the app UI
    ([dsnote_app.cpp:710-738](https://github.com/mkiol/dsnote/blob/HEAD/src/dsnote_app.cpp#L710-L738)).
  - Whisper "live" text is VAD segments merged by overlap
    ([stt_engine.cpp:597-622](https://github.com/mkiol/dsnote/blob/HEAD/src/stt_engine.cpp#L597-L622)).
- **Handy.**
  - `StreamTextEvent{committed, tentative}` is shown in the overlay
    ([transcription.rs:65-72](https://github.com/cjpais/Handy/blob/HEAD/src-tauri/src/managers/transcription.rs#L65-L72)).
  - The commit policy lives inside transcribe-cpp [unchecked].
- **hyprwhspr.**
  - "Nothing typed is ever revised (#219)".
  - Holds opening words that could become a hallucination marker ("Thank" → "thank
    you") ([live_typing.py](https://github.com/goodroot/hyprwhspr/blob/HEAD/lib/src/live_typing.py)).
- **Myna.**
  - Whisper adapter strategies: LocalAgreement, tail-mutation, fixed-head
    ([008 spec](https://github.com/canonical/myna/blob/53809a1e83/specs/008-progressive-emission/spec.md#L1-L40)).
  - Hold-to-talk through the GlobalShortcuts portal.
  - Terminal/Electron behaviour [unchecked].
- **IBus-engine route on GNOME.**
  - Requires being the active input source.
  - Vocalinux shows the cost in xkb-layout restore and focus-wait code
    ([ibus_engine.py](https://github.com/VocaHQ/vocalinux/blob/HEAD/src/vocalinux/text_injection/ibus_engine.py)).
  - A Shell extension avoids the engine switch
    ([chirag3003 doc §8](https://github.com/chirag3003/dictation/blob/HEAD/docs/research/linux-desktop-integration.md#L468)).
- **Not covered in depth.**
  - Serenade (dormant 2024, not read).
  - Talon engine (closed).
  - Caster/Dragonfly (metadata only).
  - Kaldi Active Grammar (README: decoder-level `add_word()` lexicon).
  - Numen (Vosk + dotool; partial handling not checked).
  - Aiko (not open source).

### Models (CPU, EN + pt)

Cross-model numbers come from the Handy/transcribe.cpp benchmark: FLEURS, Q8_0 GGUF,
on a Ryzen 7 4750U, 8C/16T
([pt](https://models.handy.computer/languages/pt), [en](https://models.handy.computer/languages/en)).
The i7-8565U is roughly 0.4–0.6× that [inferred]. Felipe's `base` beam-5 already runs
2.5–5× slower than this table's `base`, so measure before trusting the table.

| Model | Streaming | pt WER | en WER | x-RT 4750U | Size | License | Python |
|---|---|---|---|---|---|---|---|
| whisper tiny / base / small | no | 24.07 / 13.91 / 7.65 | 13.84 / 9.88 / 6.51 | 39.8 / 19.3 / 5.9 | 0.04–0.25 GB | MIT | faster-whisper |
| whisper large-v3-turbo | no | 4.17 | 4.38 | 1.4 | 0.83 GB | MIT | faster-whisper (too slow here) |
| parakeet-tdt-0.6b-v3 | no (buffered only) | 4.96 | 4.83 | 13.7 | 0.69 GB | CC-BY-4.0 | sherpa-onnx, onnx-asr (py≥3.10) |
| parakeet-ultra | no | 4.16 | 4.26 | 13.3 | 0.69 GB | CC-BY-4.0 | ONNX export [unchecked] |
| canary-1b-v2 | no | 4.50 | 4.47 | 8.3 | 1.07 GB | CC-BY-4.0 | NeMo/ONNX |
| nemotron-3.5-asr-streaming-0.6b | cache-aware RNN-T | 8.52 (vendor 5.5–6.3) | 7.90 | 10.6 | 0.70 GB | OpenMDW-1.1 | sherpa-onnx 2.0.4 |
| nemotron-speech-streaming-en-0.6b | cache-aware | — | 6.43 | 13.6 | 0.68 GB | NVIDIA Open Model | sherpa-onnx |
| moonshine v2 streaming small/medium | sliding-window enc | no pt | 8.55 / 7.87 | 13.5 / 9.7 | 0.18 / 0.28 GB | MIT (en) | moonshine-voice |
| Qwen3-ASR-0.6B | vLLM-only streaming | 6.57 | 4.23 | 5.3 | 0.79 GB | Apache-2.0 | GPU-oriented |
| Voxtral Mini 4B Realtime | yes | 3.87 | 6.27 | 0.6 | 4.41 GB | Apache-2.0 | infeasible on CPU |
| Vosk small-pt / small-en | yes (Kaldi) | CV 32.6 | LS 9.85 | — | 31 / 40 MB | Apache-2.0 | vosk |

- **sherpa-onnx streaming Zipformer.**
  - en/zh/ko/fr/bn models only; **no Portuguese**
    ([list](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html)).
  - Kroko-ASR claims pt [unchecked].
  - Hotwords work for transducers with `modified_beam_search`
    ([docs](https://k2-fsa.github.io/sherpa/onnx/hotwords/index.html)); NeMo transducer
    support [unchecked].
- **Kyutai STT** (`stt-1b-en_fr`, `stt-2.6b-en`): en/fr only, so it is out
  ([repo](https://github.com/kyutai-labs/delayed-streams-modeling)).
- **Moonshine.** v2 streaming is English-only
  ([arXiv 2602.12241](https://arxiv.org/html/2602.12241v1)). The toolkit has no pt
  STT ([repo](https://github.com/moonshine-ai/moonshine)).
- **Canary flash (1b/180m).** en/de/fr/es only, no pt
  ([card](https://huggingface.co/nvidia/canary-180m-flash)).
- **Distil-whisper.**
  - distil-large-v3.5 is English only
    ([card](https://huggingface.co/distil-whisper/distil-large-v3.5)).
  - The pt distil/fine-tunes are large-size, so too slow here [inferred]
    ([freds0 ptbr](https://huggingface.co/freds0/distil-whisper-large-v3-ptbr)).
- **Other models.**
  - SenseVoice: no pt.
  - Granite 4.0-1b: pt 9.60 at 2.8×.
  - Cohere Transcribe 03-2026: pt 5.18 at 4.3×.
  - Watch list: Cohere Transcribe 2 Nano (450M, 2026-12-07, no CPU numbers) and
    Granite 5.0 470m.
- **Next measurement** (not done): on the i7 with Felipe's EN + pt clips, bench
  - nemotron-3.5 int8 at 560 and 160 ms (RTF and partial stability);
  - parakeet-v3 int8 final latency and WER against the large-v3 reference;
  - `base` beam-5 as the baseline.

## 3. Sources

Apps:
- https://github.com/peteonrails/voxtype (src/transcribe/sliding_window.rs, src/output/streaming.rs, src/eager.rs, src/config/streaming.rs, docs/CONFIGURATION.md)
- https://github.com/ideasman42/nerd-dictation (nerd-dictation)
- https://github.com/mkiol/dsnote (src/dsnote_app.cpp, src/stt_engine.cpp, src/whisper_engine.cpp)
- https://github.com/cjpais/Handy (src-tauri/src/managers/transcription.rs, clipboard.rs, paste_tx/mod.rs, audio_toolkit/text.rs, audio_toolkit/chunking.rs, README.md)
- https://github.com/goodroot/hyprwhspr (lib/src/live_typing.py, docs/backends/REALTIME_WEBSOCKET.md, docs/usage/PASTE.md)
- https://github.com/OpenWhispr/openwhispr (src/utils/dictionaryPromptCap.js, dictionaryEchoFilter.js, src/helpers/clipboard.js)
- https://github.com/Beingpax/VoiceInk · https://github.com/savbell/whisper-writer · https://github.com/chidiwilliams/buzz · https://github.com/thewh1teagle/vibe · https://github.com/EpicenterHQ/epicenter
- https://github.com/collabora/WhisperLive (whisper_live/backend/base.py)
- https://github.com/KoljaB/RealtimeSTT (RealtimeSTT/core/realtime_text_stabilizer.py)
- https://github.com/canonical/myna (client/myna-desktop/src/inject/ibus.rs, specs/003-desktop-injection/, specs/008-progressive-emission/)
- https://github.com/d101c/voice-hold · https://github.com/electro-sheep/osk-dictation · https://github.com/chirag3003/dictation
- https://github.com/day253/typeless-ibus · https://github.com/PhilippeRo/IBus-Speech-To-Text · https://github.com/VocaHQ/vocalinux
- https://gitlab.gnome.org/GNOME/gnome-shell/-/blob/main/js/misc/inputMethod.js
- https://github.com/oddlama/whisper-overlay · https://github.com/talonhub/community · https://git.sr.ht/~geb/numen · https://github.com/zugaldia/speedofsound · https://github.com/daanzu/kaldi-active-grammar
- https://github.com/primaprashant/awesome-voice-typing

Models:
- https://models.handy.computer/ (pt, en pages) · https://github.com/handy-computer/transcribe.cpp
- https://k2-fsa.github.io/sherpa/onnx/nemo/nemotron-streaming.html · https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-transducer/nemo-transducer-models.html · https://k2-fsa.github.io/sherpa/onnx/hotwords/index.html · https://pypi.org/project/sherpa-onnx/
- https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b · https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b · https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3 · https://huggingface.co/nvidia/canary-180m-flash · https://arxiv.org/html/2509.14128v2
- https://arxiv.org/html/2604.14493v2 (CPU streaming benchmark)
- https://alphacephei.com/vosk/models · https://github.com/kyutai-labs/delayed-streams-modeling · https://arxiv.org/html/2602.12241v1 · https://github.com/moonshine-ai/moonshine
- https://huggingface.co/distil-whisper/distil-large-v3.5 · https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602 · https://raw.githubusercontent.com/QwenLM/Qwen3-ASR/HEAD/README.md · https://huggingface.co/FunAudioLLM/SenseVoiceSmall · https://github.com/istupakov/onnx-asr

