# scribe

Local, **bot-free** meeting note-taker. No bot joins the call — audio is
captured on-device from your own machine, then transcribed and summarized
locally (or with a cloud LLM by choice). Privacy-first; the audio never leaves
the box unless you decide to send the *text* transcript out.

Built for a CPU-only Linux laptop (PipeWire), but the design is portable.

## Status

| Stage | Command | State |
|------|---------|-------|
| Capture | `scribe capture` | ✅ works |
| Transcribe | `scribe transcribe` | ✅ works (faster-whisper, multilingual `small`; meeting dir or single audio file) |
| Diarize (optional) | `scribe diarize` | ✅ works (sherpa-onnx, CPU) |
| Summarize | `scribe summarize` | ✅ works (Claude Code CLI; provider-agnostic) |

## Setup (mise)

[mise](https://mise.jdx.dev) provides the env + task runner. It uses the system
Python (3.13). Once:

```bash
cd ~/scribe
mise trust
```

> On NixOS, runtimes are not pinned via mise (its CPython install fails here);
> for a reproducible pin, add a nix devshell. mise handles tasks + env + any
> cleanly-distributed CLI tools added later.

Then use the tasks:

```bash
mise run dev            # install deps into .venv (needed for transcribe)
mise run capture        # record (Ctrl-C to stop)
mise run transcribe     # transcribe the latest recording
mise run diarize        # optional: split 'Them' into 'Them 1..N'
mise run summarize      # summarize the latest transcript -> summary.md
```

## Capture

```bash
mise run capture                    # -> recordings/<timestamp>/{remote,mic}.wav
python -m scribe capture            # same (plain, no mise)
python -m scribe capture /some/dir  # custom output dir
# Ctrl-C to stop.
```

Recordings are written **inside the repo** at `recordings/<timestamp>/` (path
from `SCRIBE_RECORDINGS_DIR`, set by mise) and are gitignored — never
committed.

Produces **two** 16kHz mono WAVs:

- `remote.wav` — monitor of the default output sink = everyone else.
- `mic.wav` — default input source = you.

Two separate tracks give free speaker separation downstream (you vs them).

### Follows the default device live

The capture streams have no fixed target — they follow the **current default**
sink/source. Connect or disconnect Bluetooth headphones *mid-meeting* and the
capture moves to the new device automatically, in the same continuous file, no
restart. (Implemented via PipeWire `stream.capture.sink=true` for the monitor
and no-target capture for the mic; the session manager re-links on default
changes.)

Caveats: a sub-second glitch is possible at the moment of a switch; while the
default is a silent device that span records silence (correct — it follows the
default).

## Transcribe

```bash
mise run dev                              # once: install deps into .venv
mise run transcribe                       # latest recording
python -m scribe transcribe recordings/<ts>   # a specific meeting
python -m scribe transcribe --model small.en  # English-only (faster/better for EN)
python -m scribe transcribe --language pt      # force a language (default: auto)
python -m scribe transcribe ~/Downloads/voice_note.ogg  # a single audio file
```

Uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CTranslate2),
CPU-only, `int8`. The default model is multilingual **`small`** — the language is
**auto-detected per track**, so a mixed-language call works. Weights download
once to `models/` (gitignored); override with `SCRIBE_WHISPER_MODEL` /
`SCRIBE_WHISPER_LANG` or the flags above.

Because `capture` already produces **two tracks**, speakers are separated for
free — each track is transcribed on its own and the segments are merged by
timestamp. No diarization needed for the You/Them split; the optional
`diarize` stage below further splits *Them* by speaker. Writes into the
meeting dir:

- `mic.json` / `remote.json` — per-track segments + detected language (re-mergeable).
- `transcript.txt` — merged, labeled, timestamped (`[hh:mm:ss] You: …` / `Them: …`).
- `transcript.json` — structured mirror for the `summarize` stage.

Pass **a single audio file** instead of a meeting dir to transcribe something
that didn't come from `capture` — a WhatsApp voice note, a phone memo, any
format faster-whisper decodes (`.ogg`, `.opus`, `.mp3`, `.m4a`, `.wav`), with no
conversion step. There is only one track, so every line is labeled `Speaker`.
Outputs go to a **sibling dir named after the file's stem** (created if
missing): `~/Downloads/voice_note.ogg` writes `voice_note.json`,
`transcript.txt` and `transcript.json` into `~/Downloads/voice_note/`, so
`python -m scribe summarize ~/Downloads/voice_note` then works unchanged (the
note is titled after the dir). The same flags and env vars apply; `diarize`
does not, because it needs the two-track capture layout. A file named
`transcript.<ext>` is rejected — its per-file JSON would collide with the
merged `transcript.json`.

Model trade-off (CPU): `base` (fast, rougher) · `small` (default, sweet spot) ·
`medium` (slower, better). `.en` variants (`small.en`) are English-only and a
bit faster/sharper on English.

## Diarize (optional)

```bash
mise run diarize                                   # latest recording
python -m scribe diarize recordings/<ts>           # a specific meeting
python -m scribe diarize --speakers 3              # known headcount (best accuracy lever)
python -m scribe diarize --threshold 0.7           # fewer speakers (env SCRIBE_DIARIZE_THRESHOLD)
```

Splits the remote side's single *Them* into `Them 1`, `Them 2`, … — anonymous
labels numbered by speaking time (most talkative = `Them 1`). Diarizes
`remote.wav` with [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx),
relabels the remote segments, rewrites `transcript.txt` / `transcript.json`
(the latter gains a top-level `diarized` marker), and writes
`diarization.json` (parameters, raw speaker turns, label map) for inspection.
If only one remote speaker is found, the output stays plain `Them` —
byte-identical to what `transcribe` wrote.

`--threshold` applies in **auto mode only**: with no `--speakers`, larger
values merge more aggressively into fewer speakers. Passing `--speakers N`
fixes the cluster count, so the threshold is ignored. Auto mode also folds
speakers with under ~15 s of total speech into their nearest neighbor instead
of giving them a label; a forced `--speakers N` bypasses that filter too.

Re-running is cheap: only the audio is re-diarized (no re-transcription), so
tuning `--threshold` / `--speakers` costs minutes, not the hour a long
re-transcribe would. Re-running `transcribe` reverts the labels to plain
`Them` — just run `diarize` again. If you already ran `summarize`, re-run it
after `diarize` so the summary sees the split labels. `diarization.json`
describes the *last* diarize run; after a re-transcribe it is stale until you
run `diarize` again.

Models (pyannote **segmentation-3.0** ONNX, 6 MB, MIT + 3D-Speaker **CAM++**
zh-en, 28 MB, Apache-2.0) download once to `models/` (gitignored) from ungated
GitHub releases — no HuggingFace account, no torch. Speed on this CPU:
RTF ≈ 0.13–0.16 in benchmarks (8–10 min per hour of audio); allow up to
~15 min when the CPU is busy. Accuracy expectation (honest): solid for 2–3 distinct remote
voices; short interjections and rapid exchanges occasionally get the wrong
label; quality degrades with 4+ remote speakers or very similar voices.
Background and benchmarks:
[docs/research/2026-07-28-speaker-diarization-cpu-options.md](docs/research/2026-07-28-speaker-diarization-cpu-options.md).

## Summarize

```bash
mise run summarize                              # latest transcript
python -m scribe summarize recordings/<ts>      # a specific meeting
python -m scribe summarize --prompt "TL;DR in 3 bullets"  # override the prompt
python -m scribe summarize --model opus         # pass a model to the backend
```

Feeds `transcript.txt` to an LLM and writes an iwe-ready note next to it:

- `summary.md` — titled (`# Meeting — <date>`), dated, concise prose summary in
  the transcript's language. Drop it into your notes.

**Provider-agnostic, one backend shipped.** The default `claude-code` provider
shells out to the [Claude Code](https://www.claude.com/product/claude-code) CLI
(`claude -p`) — zero config, no API key, no extra dependency: it reuses your
existing login, and only the *text* transcript is sent (never audio). Adding a
backend (Anthropic SDK, Ollama, …) is just implementing a `Summarizer` and
registering it in `PROVIDERS`. Overrides follow the same `flag > env > default`
rule as transcribe:

- `--provider` / `SCRIBE_SUMMARY_PROVIDER` — backend (default `claude-code`).
- `--model` / `SCRIBE_SUMMARY_MODEL` — backend model (default: the backend's own).
- `--prompt` (literal text) / `SCRIBE_SUMMARY_PROMPT` (path to a prompt file).

## Roadmap → "our own bot"

The pipeline (capture → transcribe → summarize) works end to end. Next:

1. **more backends** — a local Ollama provider for fully-offline summaries
   (privacy over speed/quality), an Anthropic-SDK provider for streaming/control.
2. **glue** — calendar trigger, auto start/stop on meeting-app audio, notes
   written to the knowledge base.

## Hardware reality (this box: i7-8565U, no GPU)

All inference is CPU. `small` keeps roughly real-time pace for transcription
(batch, after the meeting); local summaries with a 3B/7B model run in minutes.
Hybrid path (local transcript → cloud summary) is the pragmatic default.

## Requirements

- Linux + PipeWire (`pw-record`, `pw-dump` — ship with PipeWire).
- [mise](https://mise.jdx.dev) for tasks + env (uses system Python 3.13).
- `faster-whisper` for transcribe, `sherpa-onnx` + `soundfile` for diarize
  (installed via `mise run dev`).
- The `claude` CLI ([Claude Code](https://www.claude.com/product/claude-code)) for the
  default summarize backend; optionally Ollama / an API key for other backends later.
