# Dictation live preview — options and latency bench (2026-11-29)

Goal: see the text of a dictation while still speaking, before voxtype types the
final transcript. Stack: voxtype 0.7.2 (`mode = "remote"`) → `scribe serve`
(faster-whisper `base`, int8, CPU) on an i7-8565U (4C/8T, no GPU).

## What exists

- **voxtype 0.7.2:** no preview. `--eager-processing` transcribes chunks while
  recording, but nothing is output until stop, so it only cuts the wait at the end.
- **voxtype 1.x (v1.3.2 latest):** `[whisper] streaming` + `[streaming]
  type_partials` types partials at the cursor. Per its docs this is local mode only
  (bundled whisper.cpp, measured 28 s for a 7.5 s clip here vs 1.1 s via scribe).
  OSD shows a waveform, not text, and needs wlr-layer-shell (absent on GNOME/Mutter).
- **scribe serve:** one request, one finished transcript; no streaming endpoint.

## Options

| Option | Preview lag | Notes |
|---|---|---|
| A. voxtype 1.x local streaming | multi-second (slow engine) | edits text in target app; drops remote mode |
| B. sidecar: re-decode utterance buffer ~1/s, update one GNOME notification | ~1.1–1.6 s (`base`) | final text path unchanged |
| C. B with `tiny` for the preview | ~0.5–0.9 s | rougher preview, final unchanged |
| D. true streaming model (sherpa-onnx zipformer / Vosk) | ~0.2–0.3 s (not measured) | new model + dependency; weak Portuguese |
| E. `--eager-processing` only | no preview | end latency only |

Chosen: **B**, with C as a model switch.

## Bench

Script: re-transcribe a prefix window of real continuous speech (one local mic
recording, Portuguese, language detected p=0.96 then pinned), `int8`,
`condition_on_previous_text=False`, default threads, median of 3.
faster-whisper 1.2.1 / ctranslate2 4.8.0. Timings and word counts only.

| model | window | beam 5 | beam 1 | words (b5/b1) |
|---|---|---|---|---|
| base | 2 s | 1.12 | 1.90* | 10/7 |
| base | 5 s | 1.19 | 1.05 | 20/20 |
| base | 10 s | 1.52 | 1.18 | 37/35 |
| base | 15 s | 1.65 | 1.22 | 52/49 |
| tiny | 2 s | 0.65 | 0.78 | 10/9 |
| tiny | 5 s | 0.57 | 0.56 | 22/21 |
| tiny | 10 s | 0.80 | 0.84 | 39/37 |
| tiny | 15 s | 1.26 | 0.89 | 58/57 |

(VAD on; VAD off within ±0.3 s. *single noisy cell.)

Findings:

- **Fixed floor dominates:** whisper pads every input to 30 s, so encoder cost is
  ~constant — ~1.0 s `base`, ~0.5 s `tiny` — and window length up to 15 s adds
  only 0.2–0.5 s. Implication: up to ~30 s the sidecar can simply re-decode the
  whole utterance each pass; no LocalAgreement/commit logic needed. Past 30 s
  (voxtype caps at 60 s) it needs a sliding window or committed prefix.
- Beam 1 saves ≤0.4 s and loses ~5 % words; worth it for preview only.
- A first pilot window landed in silence (0 words, VAD path ~0.01 s): the preview
  loop should skip decoding when VAD finds no speech.
- Preview loop keeps ~1 core-set busy continuously; it must stop the instant
  recording stops so the final `scribe serve` request is not delayed (worst case
  one in-flight pass, ≤1.6 s `base` / ≤0.9 s `tiny`).
- Not measured: preview vs final accuracy, effect of concurrent preview+final,
  thermal throttling over long sessions.
