# dictate-survey-algo — how open-source streaming Whisper decides what is final (2026-12-09)

Scope: commit policies of community streaming-ASR projects, read from source (shallow clones in
`/tmp/tmp.yT8cKMlvvu`, commit hashes below), plus papers/model cards via web search. Nothing run.
Prior scribe docs (2026-11-29 live-preview, 2026-12-09 preview-freeze) not repeated.

Key framing: **every surveyed project that avoids a big end-of-utterance rewrite does so by never
re-deciding committed text at the end.** The final pass decodes only the *uncommitted tail* (or the
last VAD segment), and committed text is frozen + carried as prompt. None runs an independent
full-utterance re-decode with a different model and then diffs it against the preview — which is
exactly what scribe does today, and why the release rewrite is "most of the line".

## 1. Ranked shortlist for `scribe dictate`

### 1. Commit-and-tail: frozen committed prefix, final decodes only the tail (highest value)
- **Mechanism.** During the hold, run the *final-quality* model (`base`) in the background with
  `word_timestamps=True`; commit words by LocalAgreement-2 (longest common word prefix of the last
  two passes). Committed words are typed once and never touched. On release, decode only audio
  from the last committed word's end (minus ~0.5 s overlap), with the committed text as
  `initial_prompt`; drop the overlap by matching 1–5-word n-grams against the committed tail
  (whisper_streaming `HypothesisBuffer.insert`) or a 3–4-word anchor (RealtimeSTT tail merge); if
  no anchor matches, fall back to full re-decode. `tiny` (or nothing) only shows the volatile tail
  after the committed prefix.
- **Evidence.**
  - whisper_streaming `finish()` just flushes the last uncommitted hypothesis; no final re-decode
    (`whisper_online.py:603-611`). Commit = LCP of 2 passes (`:396-417`).
  - WhisperLiveKit M5 screening (Whisper small, LocalAgreement): EOF p95 **0.41–0.74 s** after end
    of audio, vs first-visible p95 4–7 s (`benchmarks/evaluations/m5-20261107/summary.md`). End
    cost is bounded by the tail, not the utterance.
  - RealtimeSTT 1.2.0 "tail-anchored Preview": decode only newest ~3 s, join to known text; 12 s
    utterance: **149 ms tail vs ~710 ms full re-decode** (README §New in 1.2.0;
    `core/tail_transcription.py:13-19, 419-510`). "If the join cannot be proven, the server
    decodes the full turn."
- **Fit.** faster-whisper native (word timestamps, `initial_prompt`). Backspace-only OK: the release
  edit is confined to the tail (≈ last 1–3 s of speech), which also fixes problem (1) and most of
  (3): final ≈ one `base` pass on ≤ ~5 s audio (~1.0–1.2 s per 2026-11-29 bench, encoder floor)
  instead of 3–7 s. Risk: two models contending for 4 cores; consider dropping `tiny` and showing
  `base`'s latest pass for the tail (fewer passes, but each one counts toward commit). Risk 2:
  committed `base` words are final — earlier wrong word cannot be fixed by later context (same
  trade every project makes).
- **Effort.** Medium: ~150 LOC policy + replay-harness scoring (scribe already has the harness).

### 2. Pause (VAD) segmentation commits mid-hold
- **Mechanism.** Silero VAD on the stream; at ≥0.5 s of non-speech inside the hold, finalize the
  segment so far with `base` in the background, type it, reset the audio buffer, carry the text as
  prompt. At release only the last segment needs a final.
- **Evidence.** whisper_streaming `VACOnlineASRProcessor` ends the utterance on 500 ms silence and
  calls `finish()` (`whisper_online.py:629-720`); recommended (`--vac`, "Recommended").
  WhisperLive commits all but the last segment once Whisper emits >1 segment
  (`backend/base.py:607-633`). RealtimeSTT `early_transcription_on_silence` starts the final
  during the pause and discards it if speech resumes (`audio_recorder.py:557-566`).
- **Fit.** Very good: dictation has natural sentence pauses; faster-whisper already ships Silero
  (`vad_filter`). Cheap way to get ~70 % of idea 1 without agreement logic. Bounds final latency
  to the last phrase.
- **Effort.** Low–medium; combine with idea 1 (a pause is also a safe commit point).

### 3. Timestamp holdback instead of word-count holdback (AlignAtt-lite)
- **Mechanism.** Hide any word whose aligned end is within ~0.4–0.5 s of the buffer end, rather than
  "last 1 word". AlignAtt does this per decoding step from cross-attention: stop when the most
  attended frame is within `frame_threshold` frames of the end (default 25 frames = 0.5 s at
  0.02 s/frame; 4 at `is_last`) (`SimulStreaming/.../simul_whisper.py:527-531`,
  `simulstreaming_whisper.py:29`). It also always drops the last word unless the CIF model says
  the chunk ends at a word boundary (`:572-591`).
- **Evidence.** Simul-Whisper: avg absolute WER degradation **1.46 %** at 1 s chunks vs offline,
  better than LocalAgreement baseline (arXiv 2406.10052). SimulStreaming: AlignAtt best policy in
  IWSLT 2025, "~5× faster than WhisperStreaming" (README; GPU claim).
- **Fit.** True AlignAtt needs per-step decoder cross-attention, which CTranslate2 `generate`
  does not expose; WhisperLiveKit gets it by pairing the faster-whisper *encoder* with a PyTorch
  decoder (`whisperlivekit/simul_whisper/simul_whisper.py:334-345`) — torch dep, poor fit with the
  lazy-dep rule. The lite version uses faster-whisper's own DTW word timestamps post hoc: no new
  deps; cost of the extra alignment pass **not measured**.
- **Effort.** Low (lite). High (real AlignAtt).

### 4. Prompt carry-over + static vocabulary prompt (domain words)
- **Mechanism.** whisper_streaming prompts with the last 200 chars of committed text that has
  scrolled out of the buffer (`whisper_online.py:458-475`). SimulStreaming separates a scrolling
  `--init_prompt` from a non-scrolling `--static_init_prompt` "terminology relevant over all
  document" (README). WhisperLiveKit exposes `?context=` per session.
- **faster-whisper gotcha:** `hotwords` is ignored when `prefix` is set
  (`faster_whisper/transcribe.py:1542-1548`); hotwords and previous text share the
  `sot_prev` slot (max_length//2 tokens).
- **Evidence.** No numbers in the sources. Scribe's own bench (2026-12-09) was mixed per clip.
- **Fit.** Trivial; only matters with idea 1/2 (prompt needs committed text). Effort low.

### 5. Hallucination/loop guards worth adding
- Drop words from segments with `no_speech_prob > 0.9` (whisper_streaming `ts_words`,
  `whisper_online.py:142`); WhisperLive uses 0.45 (`base.py:65, 621`).
- Same-output counter: if the tail text is unchanged for N passes (default 10), force-commit it
  and advance the offset (WhisperLive `same_output_threshold`, `base.py:649-692`) — stops endless
  re-decode of a stuck tail.
- AlignAtt rewind detection: if attention jumps back >200 frames, discard the step
  (`simul_whisper.py:512-525`, `config.py:28`).
- Buffer cap: WhisperLive clips audio >25 s with no valid segment to the last 5 s
  (`base.py:34-36, 350-360`); whisper_streaming trims at a committed segment end once buffer
  >15 s (`whisper_online.py:507-513`).
- Fit: all cheap with faster-whisper. Scribe already has compression-ratio + rate guards.

### 6. Swap the live engine for a true streaming model (spike, not a tweak)
- **Mechanism.** RealtimeSTT 1.2.0's "strongly recommended" CPU profile: **Nemotron 3.5 ASR
  Streaming 0.6B int8** (cache-aware FastConformer + RNNT, sherpa-onnx; processes only new frames)
  for live text + **Parakeet TDT 0.6B v3 int8** for one authoritative final (README §Recommended
  Engine Profiles). Plus "live flush": at a pause, decode unfinalized audio on a copy of the
  streaming state — **48 ms** on a 12 s utterance (README).
- **Evidence.** Parakeet ("Orukeet") 5 s audio **107 ms** on their x86 host, 7 threads
  (`docs/engines/sherpa-onnx.md:286-288`; host CPU unstated). WLK M5: Nemotron EOF p95
  0.05–0.12 s vs Whisper-small LA 0.41–0.74 s; WER en 19.3 % vs 11.7 % (worse), fr 15.0 % vs
  17.7 % (better) (`summary.md`).
- **Fit.** Portuguese: pt-BR listed as transcription-ready per a mirror of the model card
  (secondary; official table not checked); ONNX-community reports pt_br FLEURS WER 9.05.
  Parakeet v3 covers 25 European languages (pt included — inferred from "25 European", not
  checked). New deps (sherpa-onnx/onnxruntime), new model license (NVIDIA Open Model Data
  Warehouse License v1.1 per RealtimeSTT table, `sherpa-onnx.md:60`). Not faster-whisper.
  Still a two-model final → same rewrite problem unless combined with idea 1's tail splice.
- **Effort.** High. Worth a bench on scribe's replay clips before anything else in this row.

### Not recommended
- **CarelessWhisper / WhisperRT** (arXiv 2508.12301, v2 Apr 2026): causal-encoder LoRA fine-tune,
  <300 ms chunks; CC BY-NC weights; research code. Skip.
- **Moonshine v2 streaming** (arXiv 2602.12241, Feb 2026): sliding-window encoder, ~69 ms/chunk on
  Linux x86 for Tiny (third-party, unverified); RealtimeSTT adapter is English-only
  (`sherpa-onnx.md:19`). Skip unless dictating English.
- **Prefix-forcing the final with preview text**: pins `tiny`'s errors into the final (scribe
  2026-12-09 already saw prefix pins shown words). Only safe when the forced text came from the
  final model itself (idea 1).
- **Shorter encoder window**: whisper.cpp has `--audio-ctx` to shrink the 30 s encoder
  (`stream.cpp:25, 62`); faster-whisper has `chunk_length`, but whether CTranslate2 accepts
  <3000 frames without quality loss was **not checked**.

## 2. Per-project notes

### ufal/whisper_streaming — LocalAgreement-2 (MIT; last commit 2025-11-12 `6da90b4`; README: "becoming outdated, replaced by SimulStreaming")
- Commit: LCP of the last 2 passes' timestamped words (`HypothesisBuffer.flush`,
  `whisper_online.py:396-417`). New words kept only if they start after
  `last_committed_time − 0.1 s`; 1–5-gram overlap with committed tail removed (`:371-394`).
- Buffer trimming: "segment" (default) cuts audio at the end of the second-to-last Whisper segment
  that is already committed, once buffer > 15 s (`:507-562`); "sentence" needs a tokenizer.
- Prompt: last 200 chars of committed text outside the buffer (`:458-475`).
- Same model for partial and final; `finish()` emits the uncommitted buffer as-is (`:603-611`).
- faster-whisper call: `beam_size=5, word_timestamps=True, condition_on_previous_text=True`
  ("beam 5 faster and better than 1", `:130-136`).
- VAC: Silero, 500 ms silence ends utterance (`:629-720`). `--min-chunk-size` 1.0 s.
- Latency: 3.3 s on long-form, GPU large (paper abstract in README). CPU int8: "works, but slow,
  appx 10-times than cuda" (`:125-127`).

### ufal/SimulStreaming — AlignAtt (MIT; last commit 2026-06-19 `077ea37`; no releases)
- Commit by attention: decode token-by-token; stop when most-attended encoder frame is within
  `frame_threshold` (25) frames of audio end; emitted tokens are appended to `self.tokens` and
  forced as context next time — append-only by construction (`simul_whisper.py:333-602`).
- Last word dropped unless CIF end-of-word model fires (`:572-591`); `is_last` uses threshold 4
  and keeps all (`:403, 527`).
- Rewind guard (`:512-525`); `audio_max_len` 30 s; KV cache reuse within a pass.
- Torch-only backend (own Whisper fork), default large-v3, beams 1. README: "works also on CPU but
  would be too slow for real-time" (large-v3).
- Prompting: `--init_prompt`, `--static_init_prompt`, `--max_context_tokens`.

### QuentinFuxa/WhisperLiveKit (Apache-2.0; v0.2.28 2026-11-22, last commit 2026-12-08 `16aeaf8`; very active)
- Default policy SimulStreaming (AlignAtt); `--backend-policy localagreement` alternative
  (README:409). AlignAtt on faster-whisper = CT2 encoder + torch decoder
  (`simul_whisper/simul_whisper.py:334-345`).
- Output model: committed lines (append-only) + volatile `buffer_transcription` field; diff
  protocol only appends lines and replaces buffer fields (`diff_protocol.py:1-23`).
- Many non-Whisper backends now (Voxtral, Qwen3-ASR, Nemotron, Canary). Reproducible bench with
  EOF latency metric; M5 numbers quoted above. No CPU x86 Whisper numbers in the repo (not found).

### collabora/WhisperLive (MIT; v0.11.0 2026-11-30, last commit 2026-12-03 `209fc24`)
- Segment-based commit: when Whisper returns >1 segment, all but the last are committed; last is
  the volatile partial (`backend/base.py:607-645`). Offset advances to the last committed segment
  end (`:633, 690-692`).
- Stuck-tail commit: same partial text 10× → commit + advance (`:649-692`).
- `no_speech_thresh` 0.45; audio < 1.0 s skipped (`:171`); clip >25 s → keep 5 s (`:34-36`).
- Same model for partial/final; faster-whisper, TensorRT, OpenVINO backends; optional VAD;
  `initial_prompt`, `hotwords` pass-through (`faster_whisper_backend.py:209-240`).

### KoljaB/RealtimeSTT (Apache-2.0; v1.2.0 2026-11-11 `3574c24`; very active)
- Two-tier by default: realtime model `tiny` every 0.2 s (`realtime_processing_pause`), main model
  (default `tiny`, beam 5) once at end of utterance after 0.6 s silence
  (`audio_recorder.py:67-73, 179-180`). Realtime beam 3.
- Stabilizer (`core/realtime_text_stabilizer.py:16-35`): per-character evidence — a char is stable
  after ≥2 confirmations spanning ≥0.6 s; a space needs 4 confirmations + stable right context;
  punctuation 4; first prefix 2 over ≥0.8 s; single outlier passes (similarity < 0.35) ignored.
  This is a refined LocalAgreement with time evidence and outlier rejection.
- Tail final ("Preview tail mode"): final model on last 3 s, joined at a 3–4-word exact (or
  edit-distance-1 fuzzy) anchor; unproven join → full re-decode (`tail_transcription.py`).
- Optional "ultrafast" second streaming lane may append only "a bounded, safely anchored suffix"
  to the authoritative realtime text (`audio_recorder.py:360-375`).
- CPU recommendation moved off Whisper to Nemotron streaming + Parakeet (see idea 6).

### ggml-org/whisper.cpp `examples/stream` (MIT; master 2026-12-08 `45acbba`)
- README calls it "a naive example". Step mode: every `--step` (3 s default) re-decode last
  `--length` (10 s) + `--keep` 200 ms; single segment, no timestamps; line rewritten in place;
  new line every `length/step − 1` steps — no agreement at all (`stream.cpp:20-35, 137-143,
  408`). `--keep-context` feeds previous tokens as prompt (`:338-339, 415-422`).
- VAD mode (`--step 0`): transcribe last `--length` only after energy VAD sees silence.
- `--audio-ctx` shrinks encoder context (CPU speed knob, accuracy cost).

### speaches-ai/speaches (MIT; last commit 2026-04-17 `993994f`)
- OpenAI-compatible server; "streaming" = streaming segments of a normal transcription. No
  LocalAgreement code found in `src/` (grep). Low relevance.

### WhisperX (not cloned)
- Batched offline VAD-cut transcription + wav2vec2 alignment; no streaming commit policy (from
  general knowledge, not checked this session). Low relevance.

## 3. Sources
- whisper_streaming: https://github.com/ufal/whisper_streaming (`whisper_online.py` @6da90b4);
  paper https://aclanthology.org/2023.ijcnlp-demo.3/
- SimulStreaming: https://github.com/ufal/SimulStreaming
  (`simulstreaming/whisper/simul_whisper/simul_whisper.py`, `config.py`, `simulstreaming_whisper.py`
  @077ea37); paper https://aclanthology.org/2025.iwslt-1.41/
- Simul-Whisper: https://arxiv.org/abs/2406.10052
- WhisperLiveKit: https://github.com/QuentinFuxa/WhisperLiveKit (README,
  `whisperlivekit/diff_protocol.py`, `whisperlivekit/simul_whisper/simul_whisper.py`,
  `benchmarks/evaluations/m5-20261107/summary.md` @16aeaf8)
- WhisperLive: https://github.com/collabora/WhisperLive (`whisper_live/backend/base.py`,
  `faster_whisper_backend.py` @209fc24)
- RealtimeSTT: https://github.com/KoljaB/RealtimeSTT (README, `RealtimeSTT/audio_recorder.py`,
  `RealtimeSTT/core/realtime_text_stabilizer.py`, `core/tail_transcription.py`,
  `docs/engines/sherpa-onnx.md` @3574c24)
- whisper.cpp stream: https://github.com/ggml-org/whisper.cpp/tree/master/examples/stream (@45acbba)
- speaches: https://github.com/speaches-ai/speaches (@993994f)
- faster-whisper 1.2.1 `transcribe.py:1532-1565` (scribe venv, read-only)
- Nemotron 3.5 ASR streaming: https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b ;
  pt-BR tier via mirror https://huggingface.co/PhysShell/nemotron-3.5-asr-streaming-0.6b ;
  https://huggingface.co/onnx-community/nemotron-3.5-asr-streaming-0.6b-onnx-int4
- CarelessWhisper/WhisperRT: https://arxiv.org/abs/2508.12301
- Moonshine v2: https://arxiv.org/abs/2602.12241

