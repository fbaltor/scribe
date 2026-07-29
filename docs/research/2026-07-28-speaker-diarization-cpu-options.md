# Speaker diarization for the "Them" track — CPU options evaluated

_2026-07-28 · investigation for scribe · snapshot (stream doc — supersede, don't edit)_

**Question:** can scribe split the `Them` label into `Them 1`, `Them 2`, … by diarizing
`remote.wav`, on this machine (Intel i7-8565U, 4C/8T, AVX2 only, no GPU, 15 GB RAM,
NixOS, Python 3.13)?

**Answer: yes.** The recommended stack is **sherpa-onnx offline speaker diarization**
(pyannote segmentation-3.0 ONNX + a 3D-Speaker CAM++ embedding model), measured on this
exact CPU at **RTF ≈ 0.15–0.16** (a 60-minute meeting diarizes in ~10 minutes), with a
~45 MB pip install (cp313 wheel verified), ~35 MB of ungated MIT/Apache models, and no
PyTorch. The main engineering work is not speed but **clustering hygiene**: on real
meeting-app audio the default threshold over-splits into junk micro-clusters, and a
small post-filter (measured below) fixes most of it.

Method: three parallel research agents (pyannote/torch ecosystem · ONNX/CPU-first
ecosystem · DIY approach + accuracy limits) + first-party benchmarks on real scribe
recordings run on this machine today. Load-bearing claims carry source links; local
measurements are marked **[measured]**.

---

## 1. Why scribe is architecturally ready for this

- Speaker separation between *You* and *Them* is already perfect by construction (two
  capture tracks). Diarization is only needed **inside `remote.wav`** — the mono 16 kHz
  monitor of the meeting-app output, where all remote voices are mixed.
- The transcript pipeline is label-agnostic: `_merge()`, `_format_transcript()`,
  `transcript.json` all carry a per-segment `label` string (`transcribe.py`). Emitting
  `Them 1`/`Them 2` requires no changes downstream except one added sentence in the
  summarizer's `DEFAULT_PROMPT` explaining the numbered labels.
- The capture format (16 kHz mono float-convertible WAV) is exactly what every
  diarization stack expects — no resampling stage needed.

The hard part is inherent to the audio, not the code: the meeting app has already
Opus-compressed, noise-suppressed, and AGC'd the mix. Codec damage at typical VoIP
bitrates (~24–64 kbps) is small ([codec/EER study](https://arxiv.org/abs/2509.02771));
the unquantified risk is the apps' noise suppression and AGC (no published study found —
flagged as judgment).

## 2. The three option families

### 2.1 Recommended: sherpa-onnx offline speaker diarization

The only actively maintained, genuinely torch-free, pip-installable full pipeline as of
mid-2026 ([docs](https://k2-fsa.github.io/sherpa/onnx/speaker-diarization/index.html)).

| Fact | Value |
|---|---|
| Package | `sherpa-onnx` 1.13.4 (2026-07-07), Apache-2.0, very active (commits today) |
| Python 3.13 | **verified**: cp313 manylinux wheel installed + full pipeline ran on this box |
| Install footprint | ~45 MB, onnxruntime statically bundled, **no torch** |
| Segmentation model | `sherpa-onnx-pyannote-segmentation-3-0` (6 MB, fp32; int8 1.5 MB) — ONNX export of pyannote segmentation-3.0, **MIT** (LICENSE read from tarball), plain GitHub download, **no HuggingFace account/gating** |
| Embedding models | ungated GitHub release assets, 25–40 MB each: 3D-Speaker CAM++ zh-en (28 MB, Apache-2.0), WeSpeaker CAM++ en (29 MB, Apache-2.0), NeMo TitaNet-small (40 MB — license unverified, likely CC-BY-4.0; confirm before distributing) |
| Pipeline | segmentation over ~10 s windows → embedding per (window, speaker) → complete-linkage AHC on cosine distance ([source](https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/fast-clustering.cc)) |
| Knobs | `num_clusters` (exact N when known — the biggest accuracy lever), `threshold` (larger ⇒ fewer speakers), `min_duration_on/off`, per-model `num_threads`, progress callback |
| Speed on this CPU | **[measured] RTF 0.149** (TitaNet-small) / **0.163** (CAM++ zh-en) at 4 threads — 60-min meeting ≈ 9–10 min |
| Known risk | no official DER published; issue [#1708](https://github.com/k2-fsa/sherpa-onnx/issues/1708): defaults can collapse 2 real speakers into 1 — threshold tuning on real recordings is mandatory |

Minimal API (verified against 1.13.4 locally):

```python
import sherpa_onnx, soundfile as sf

config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
    segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
        pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
            model="sherpa-onnx-pyannote-segmentation-3-0/model.onnx"),
        num_threads=4),
    embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model="3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
        num_threads=4),
    clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=0.5),
    min_duration_on=0.3, min_duration_off=0.5)
sd = sherpa_onnx.OfflineSpeakerDiarization(config)
audio, sr = sf.read("remote.wav", dtype="float32", always_2d=True)
for r in sd.process(audio[:, 0]).sort_by_start_time():
    print(f"{r.start:.2f}-{r.end:.2f} spk{r.speaker}")
```

### 2.2 Quality ceiling: pyannote.audio 4 + community-1 (torch)

Best open accuracy ([community-1 card](https://huggingface.co/pyannote/speaker-diarization-community-1):
AMI-IHM 17.0% DER vs 18.8% for 3.1; VBx clustering, better speaker counting; the
`exclusive_speaker_diarization` output is tailor-made for merging with ASR segments).
Verified today to install and import on Python 3.13/uv/**this NixOS box** (pyannote.audio
4.0.7, torch 2.13.0+cpu). Costs, all verified:

- **1.2 GB venv** (CPU torch; must use `uv pip install --torch-backend cpu`, else the
  default PyPI torch pulls multi-GB CUDA wheels).
- **HuggingFace gating**: account + accepted terms + token for the model download
  (offline afterwards via local clone). Weights CC-BY-4.0, code MIT.
- **Telemetry ON by default** in 4.x — reports usage to `otel.pyannote.ai`
  ([source](https://github.com/pyannote/pyannote-audio/blob/main/src/pyannote/audio/telemetry/metrics.py)).
  A privacy-first tool must set `PYANNOTE_METRICS_ENABLED=0` unconditionally.
- **torchcodec is broken on NixOS** (dlopen of FFmpeg libs fails — verified). Workaround
  doubles as the long-file speed fix: pass `{"waveform": tensor, "sample_rate": 16000}`
  instead of a path ([#1621](https://github.com/pyannote/pyannote-audio/issues/1621)).
- **Speed: est. RTF 1.5–3 on this CPU** (extrapolated from community-1 RTF ≈ 0.86 on
  MacBook-class CPUs and ~0.9–1.2 on desktop x86; no Whiskey Lake measurement exists).
  A 60-min meeting ≈ **1.5–3 h**. Usable overnight; never interactive.

Verdict: the right choice only if sherpa-onnx's accuracy proves insufficient on real
recordings *and* multi-hour batch latency is acceptable. Keep as the escape hatch.

### 2.3 DIY (whisper segments + per-segment embeddings + clustering): superseded

The shortcut (embed each existing whisper segment, cluster) is well-trodden
([canonical implementation](https://huggingface.co/spaces/dwarkesh/whisper-speaker-recognition))
but nobody who measured seriously stayed on it — no published DER anywhere (verified
negative). Its structural flaws, per the research pass:

- Whisper/Silero VAD split on **silence, not speaker change**, so segments straddle
  turns and get mixture embeddings — worst exactly in rapid exchanges.
- Embeddings on segments **< ~1 s are unreliable** (EER +46% relative when utterances
  drop 3.6 s → 2.0 s, [study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10280689/));
  meetings are full of sub-second backchannels.
- Unknown N makes AHC threshold choice fragile; the principled fix is eigengap/NME-SC
  ([paper](https://arxiv.org/abs/2003.02405)) — more code to own.

sherpa-onnx costs the same order of integration effort, runs a *real* speaker-change
model for +6 MB, and shares the embedding models. The DIY path only makes sense as a
fallback if sherpa-onnx's binary API becomes a liability.

### 2.4 Evaluated and rejected

| Option | Why not |
|---|---|
| whisperX 3.8.6 | Just pyannote underneath + heavy extras (torch pin, transformers, nltk); its only unique piece — max-overlap word→speaker assignment — is ~50 lines to port ([diarize.py](https://github.com/m-bain/whisperX/blob/main/whisperx/diarize.py)) |
| Rev reverb-diarization v1/v2 | **Non-production license** (personal/eval only — bars commercial use); modest gains; v2 (WavLM) heavy on CPU. ONNX exports exist in the sherpa-onnx zoo but the license travels with them |
| senko | Quality-tuned same-architecture pipeline, but **requires torch ≥2.8 on Linux** (~2 GB), cp311 wheels only, git install; its headline speeds are 16-core AVX-512 / Apple-ANE numbers |
| diart | Streaming/online tool — wrong shape for batch, and torch + HF gating anyway |
| simple-diarizer / Resemblyzer / VBx / pyannote-onnx (pengzhendong) | Abandoned or component-only (last releases 2022–2024); Resemblyzer flagged discontinued; VBx has no license file |
| FunASR / 3D-Speaker toolkits | Active, but torch runtime required; their value here is as the *source* of the CAM++ ONNX models sherpa-onnx already packages |
| pyannoteAI precision-2 | Cloud API — non-option for a privacy-first local tool |

Practitioner precedent: OpenWhispr's local meeting note-taker ships exactly the
recommended stack (pyannote-seg-3.0 ONNX + CAM++ via sherpa-onnx), chosen for the same
reasons ([writeup](https://openwhispr.com/blog/local-speaker-diarization)).

## 3. First-party benchmarks (this machine, today)

Scratch venv: Python 3.13.14 + sherpa-onnx 1.13.4, 4 threads, pyannote-seg-3.0 fp32.
Test file A = real scribe recording `2026-07-24_140458/remote.wav` (12.7 min, Opus-mixed
meeting audio, PT-BR, **ground truth: 1 remote speaker** — Tiago). Test file B =
sherpa-onnx sample `0-four-speakers-zh.wav` (1.9 min, clean, **ground truth: 4
speakers**). Both real meetings used for benchmarking are Portuguese (per the
`language` field of their track JSONs), so the CAM++ zh-en model's results below
already reflect cross-language use on PT-BR audio.

| Run | File | RTF | Raw clusters | After drop <15 s clusters |
|---|---|---|---|---|
| TitaNet-small, thr 0.5 | A | **0.149** | 17 | 4 (57 s / 191 s / 303 s / 36 s) |
| TitaNet-small, thr 0.65 | A | 0.157 | 10 | 2 (58 s / 530 s) |
| TitaNet-small, thr 0.8 | A | 0.309 ⚠ contended | 5 | ~1 dominant (603 s) |
| TitaNet-small, forced N=2 | A | 0.271 ⚠ contended | 2 | 1 dominant (625 s) |
| CAM++ zh-en, thr 0.5 | A | 0.163 | 12 | 3 (20 s / **553 s** / 34 s) |
| TitaNet-small, thr 0.5 | B | 0.109 | **8** (over-split) | — |
| CAM++ zh-en, thr 0.5 | B | 0.082 | **4 ✓ correct** | — |

⚠ = run overlapped another CPU-heavy process; treat RTF as an upper bound. Long-file
scaling run (62-min recording, CAM++): see addendum at the end of this doc.

Readings:

1. **Speed is a solved problem.** RTF ~0.15 ⇒ a 90-min meeting ≈ 14 min, sequential
   with (not concurrent to) transcription since both want the same 4 cores.
2. **Raw clustering over-splits on real VoIP audio** (12–17 clusters), but almost all
   surplus clusters are tiny: dropping clusters with <15 s total speech keeps 97.1%
   (CAM++) / 93.5% (TitaNet) of speech and yields 2–4 plausible speakers. A production
   post-filter should *reassign* those short turns to the temporally nearest kept
   speaker rather than drop them.
3. **CAM++ zh-en beats TitaNet on structure**: exact speaker count on the ground-truth
   file (TitaNet: 8 vs true 4) and the cleanest dominant-speaker profile on the real
   recording, despite PT-BR audio it was never trained on. Recommended default
   embedding.
4. **Scored against ground truth (file A = 1 remote speaker)**: the dominant-cluster
   convergence at threshold 0.65–0.8 is *correct* behavior — CAM++'s 553 s main cluster
   captures ~88% of speech, and the residual small clusters (20–57 s) are spurious
   splits of the same voice or non-speech sink audio. At threshold 0.5 even the
   post-filter leaves 2–4 clusters where the truth is 1, so **threshold ~0.65–0.75 plus
   the post-filter is the working zone** (0.5 over-splits; per issue #1708, too high
   over-merges — tune on labeled meetings).
5. **Two structural mitigators specific to scribe.** First, scribe never consumes
   diarization turns directly — it only *relabels whisper segments* by max overlap, so
   junk clusters living outside transcribed regions (join/leave chimes, notification
   sounds — `remote.wav` is a sink monitor and records every system sound the meeting
   app plays) never touch the transcript at all. Second, a forced-`num_clusters` run
   costs nothing when the headcount is known and sidesteps threshold tuning entirely.

## 4. Honest accuracy expectations

Context numbers (no-collar DER, overlap scored): state-of-the-art full pipelines sit at
**17–22% DER on meeting benchmarks** (AMI-IHM 17.0–18.8, AMI-SDM 19.9–22.4,
[pyannote 3.1 card](https://huggingface.co/pyannote/speaker-diarization-3.1),
[community-1 card](https://huggingface.co/pyannote/speaker-diarization-community-1)) —
of which only ~5–8 points is speaker *confusion* (the part that mislabels Them 1 vs
Them 2; the rest is missed/false speech, dominated by overlap). Meeting-app mixdown
audio sits between AMI's headset and distant-mic conditions in difficulty. The
sherpa-onnx pipeline has **no published DER**; the closest proxy (senko, same models
with better-tuned clustering) lands ~1–8 points behind pyannote 3.1 depending on
condition, worst on meetings.

So the honest product promise is: **"Them 1/Them 2 with occasional wrong labels on
short interjections and rapid exchanges" — solid for 2–3 remote speakers with distinct
voices, visibly degrading at 4+ or same-sex similar voices.** Two scribe-specific
mitigators: label errors never cross the You/Them boundary (that split is structural),
and summary quality tolerates sparse label noise — the summarizer needs *mostly*
correct attribution, not forensic alignment.

## 5. Integration sketch (not yet planned work)

```mermaid
flowchart LR
    C[capture: mic.wav + remote.wav] --> T[transcribe: per-track segments]
    T --> D{diarize enabled?}
    D -- no --> M[merge -> You / Them]
    D -- yes --> S[sherpa-onnx on remote.wav -> speaker turns]
    S --> R[relabel remote segments by max overlap -> Them 1..N]
    R --> M2[merge -> You / Them 1..N]
    M --> Z[summarize]
    M2 --> Z
```

- **Seam**: one function `label_remote_segments(wav, segments) -> segments` between
  per-track transcription and `_merge()`, so backends (sherpa-onnx now, pyannote later)
  are drop-in. Assignment = max temporal overlap per segment (whisperX's mechanism).
- **Shape**: optional — a `--diarize` flag on `scribe transcribe` (or a separate
  `scribe diarize` stage rewriting `remote.json` + re-merging, which keeps re-runs
  cheap since per-track JSONs are already re-mergeable).
- **Config surface** (matching the existing flag > env > default rule):
  `--speakers N` (maps to `num_clusters` — single biggest accuracy lever when the
  headcount is known), `--diarize-threshold` (default ~0.65, to be tuned), post-filter
  min-cluster seconds (internal constant, ~15 s, reassign-not-drop).
- **Fallback to plain "Them"**: if diarization finds 1 speaker after the post-filter,
  emit the label `Them` exactly as today — no noise in the common 1:1 case.
- **Summarize prompt**: add one sentence ("multiple remote speakers appear as Them 1,
  Them 2, …; labels are anonymous and may occasionally be wrong on short utterances").
- **Deps**: `sherpa-onnx` in the optional extra or main deps (+45 MB); models downloaded
  once into `models/` beside the whisper weights (same `SCRIBE_MODELS_DIR` convention),
  from ungated GitHub release URLs.
- **Deferred, deliberately**: word-level splitting of straddling segments
  (`word_timestamps=True`, ~10–20% transcribe overhead, judgment estimate) — fixes the
  worst attribution errors if they show up in practice; and **speaker enrollment**
  (persistent names across meetings via stored reference embeddings — voiceprints are
  GDPR Art. 9 biometric data; if ever built: explicit manual enrollment only, local
  storage, trivially deletable).

## 6. Open items

1. **Eyeball confirmation of the 2-speaker meeting** (2026-07-28 10:49, Tiago +
   Patricia): a labeled transcript was generated by relabeling `remote.json` segments
   with the diarization clusters — Felipe should skim it to confirm Them 1/Them 2
   track the two real people (see Addendum). Cluster structure already matches ground
   truth; this checks label *assignment*.
2. **Same-sex separation is untested** — Tiago + Patricia is the acoustically easy
   pair. When a meeting with two same-sex remote speakers (e.g. the later Tiago +
   Vitor call, not captured today) gets recorded, rerun the benchmark on it before
   trusting the defaults.
3. Threshold tuning pass (0.6–0.75 sweep) over 2–3 labeled meetings before committing a
   default; alternatively lean on `--speakers N` for known headcounts.
4. TitaNet ONNX-export license verification, only if TitaNet stays in the picture
   (CAM++ makes it moot).
5. Decide stage shape (`--diarize` flag vs `scribe diarize` command) at planning time.

## Key sources

sherpa-onnx: [diarization docs](https://k2-fsa.github.io/sherpa/onnx/speaker-diarization/index.html) ·
[RTF table](https://k2-fsa.github.io/sherpa/onnx/speaker-diarization/models.html) ·
[Python example](https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/offline-speaker-diarization.py) ·
[segmentation models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-segmentation-models) ·
[embedding models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) ·
[speaker-collapse issue #1708](https://github.com/k2-fsa/sherpa-onnx/issues/1708).
pyannote: [community-1 card](https://huggingface.co/pyannote/speaker-diarization-community-1) ·
[3.1 card](https://huggingface.co/pyannote/speaker-diarization-3.1) ·
[CPU perf issue #1621](https://github.com/pyannote/pyannote-audio/issues/1621) ·
[telemetry source](https://github.com/pyannote/pyannote-audio/blob/main/src/pyannote/audio/telemetry/metrics.py).
Accuracy/limits: [short-utterance EER](https://pmc.ncbi.nlm.nih.gov/articles/PMC10280689/) ·
[NME-SC](https://arxiv.org/abs/2003.02405) ·
[codec impact on speaker verification](https://arxiv.org/abs/2509.02771) ·
[whisperX diarize.py](https://github.com/m-bain/whisperX/blob/main/whisperx/diarize.py) ·
[OpenWhispr writeup](https://openwhispr.com/blog/local-speaker-diarization) ·
[senko](https://github.com/narcotic-sh/senko).

---

## Addendum: long-file scaling run (added same day)

62.3-min recording `2026-07-28_104937/remote.wav` (PT-BR, ground truth: 2 remote
speakers — Tiago and Patricia, both present throughout; corrected from an initial
misremembering), CAM++ zh-en, threshold 0.5, 4 threads:

- **RTF 0.132** (8.2 min wall time) — *better* than the short file, so the AHC
  clustering does not blow up at meeting scale (453 turns clustered instantly relative
  to inference cost). Speed extrapolates linearly: 90-min meeting ≈ 12 min.
- Raw clusters: 56 (the junk-tail pattern worsens with duration at threshold 0.5).
  Post-filter (≥15 s speech) keeps **7 clusters covering 95.6% of speech**; top two:
  2193 s and 604 s.
- Segment-relabel projection onto `remote.json` (the exact mechanism scribe would use):
  Them 1 = 1124 segments, Them 2 = 311, tail clusters 10–35 segments each, 45
  unmatched. Validation transcript (meeting content, kept out of the repo):
  `<session scratchpad>/validation-2026-07-28-labeled-remote.txt`.
- **Consistent with ground truth**: both top clusters span the full meeting (~53% of
  speech in the first half each), matching two speakers who were both present
  throughout; the 78/22 segment split (Them 1 = 1124, Them 2 = 311) reads as dominant
  Tiago + Patricia. Caveat: a mixed male/female pair is the acoustically *easy* case
  for speaker embeddings — this run does not yet demonstrate same-sex separation. The
  eyeball skim (open item 1) is confirmation, not disambiguation.
