# scribe

Local, **bot-free** meeting note-taker. No bot joins the call — audio is
captured on-device from your own machine and transcribed locally; the optional
`reconcile` stage and the `summarize` stage call an LLM (a cloud one by
default, swappable). Privacy-first; the audio never leaves the box, and the
*text* transcript only goes out on the stages you choose to run.

Built for a CPU-only Linux laptop (PipeWire), but the design is portable.

## Status

| Stage | Command | State |
|------|---------|-------|
| Capture | `scribe capture` | ✅ works |
| Transcribe | `scribe transcribe` | ✅ works (faster-whisper, multilingual `small`; meeting dir or single audio file) |
| Diarize (optional) | `scribe diarize` | ✅ works (sherpa-onnx, CPU) |
| Reconcile (optional) | `scribe reconcile` | ✅ works (LLM label merge; Claude Code CLI) |
| Summarize | `scribe summarize` | ✅ works (Claude Code CLI; provider-agnostic) |
| Serve (side door) | `scribe serve` | ✅ works (local OpenAI-compatible speech-to-text HTTP server for dictation clients) |
| Dictate (side door) | `scribe dictate` | ⏸ parked 2026-12-11: live-rewrite preview committed (`--key F8`); next = owner's live check, then slice 3 (grab Right Ctrl). Resume: `~/.claude/research/relay/park/w2H-p6.md` |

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
mise run reconcile      # optional: LLM-merge over-split 'Them N' labels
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
note is titled after the dir). The same flags and env vars apply; `diarize` and
`reconcile` do not — the first needs the two-track capture layout, the second
the `Them N` labels that layout produces. A file named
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
of giving them a label; a forced `--speakers N` bypasses that filter too. If a
low threshold leaves too *many* labels (one person split across several
`Them N`), the optional `reconcile` stage below merges them back from
conversational evidence.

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

## Reconcile (optional)

```bash
mise run reconcile                                   # latest recording
python -m scribe reconcile recordings/<ts>           # a specific meeting
python -m scribe reconcile --speakers 5              # hint: at most 5 real remote speakers
python -m scribe reconcile --model opus              # pass a model to the backend
```

Acoustic diarization on compressed meeting audio tends to **over-split**: one
real person comes back as several `Them N`. Text carries the complementary
evidence — a question is not answered by its asker, one "I" finishes a thought
across a label boundary, people use each other's names — so the two stages
compose: run `diarize` at a *lower* `--threshold` so it errs toward
over-splitting, then let `reconcile` merge semantically. (The over-split
evidence comes from the same benchmarking as the diarize notes:
[docs/research/2026-07-28-speaker-diarization-cpu-options.md](docs/research/2026-07-28-speaker-diarization-cpu-options.md).)

The stage sends the labeled transcript plus per-label speaking-time statistics
(and your `--speakers` hint) to an LLM, and the model answers with **only a
merge mapping — never transcript text**, e.g. `{"Them 6": "Them 4"}`. That
mapping is validated mechanically against the labels actually present (unknown
or invented labels, `You`, self-merges and cycles are all refused, with nothing
written) and then applied by the code, so the model cannot rewrite a single
word of what was said. Surviving labels are renumbered by speaking time, the
same rule `diarize` uses; if a merge leaves only one remote speaker, the labels
collapse to plain `Them`.

**It merges but never splits.** An LLM can tell from conversational evidence
that two labels are one person, but it can never split a label — the text
inside one holds no boundary evidence. Three consequences worth internalizing:

- **Check the surviving speaker count after each run** — the stderr summary
  reports it (`-> merged 3 label(s); 4 remote speaker(s) remain`). The model
  may undershoot your hint: on a real 13-minute call with 5 remote
  participants, diarized at threshold 0.5 into 7 labels, `--speakers 5`
  came back with 4.
- **An over-merge cannot be undone from within `reconcile`.** Re-running it
  only merges further. The reset is re-running `diarize` (cheap — no
  re-transcription) and reconciling again with a tighter `--prompt` or no hint
  at all.
- **`--speakers` means different things on adjacent stages.**
  `diarize --speakers N` *forces* exactly N acoustic clusters;
  `reconcile --speakers N` is an *upper-bound hint* passed to the LLM, which
  may return fewer (or ignore it). `mise run diarize --speakers 5 && mise run
  reconcile --speakers 5` reads like one setting but is two different ones.

Segments themselves are never touched: only `label` values change, so segment
count, timestamps and text are preserved exactly (verified on that same real
run: 292 segments and total speaking seconds identical before and after, one
`claude -p` call). With fewer than two numbered `Them N` labels there is
nothing to merge, so the stage exits successfully **without calling the LLM**
and without writing anything. An empty merge mapping ("all labels are distinct
people") is a valid answer: the transcript is left byte-identical and the run
is still recorded — note that this byte-identity assumes the input is already
diarize-ranked by speaking time, since `reconcile` renumbers unconditionally; a
hand-edited or mis-ranked `transcript.json` gets its labels rewritten even when
nothing merges.

Writes into the meeting dir:

- `transcript.txt` / `transcript.json` — rewritten with the merged labels; the
  JSON keeps its `diarized` marker and gains a `reconciled` one (provider,
  model, hint, and a label map that stays **cumulative** back to the labels
  `diarize` originally emitted, even across repeated reconcile runs).
- `reconciliation.json` — parameters, per-label statistics before and after,
  the raw mapping as the model returned it, and its rationale. It describes the
  **last** reconcile run only.

**Provider-agnostic, one backend shipped** — the same seam as `summarize`. The
default `claude-code` provider shells out to the
[Claude Code](https://www.claude.com/product/claude-code) CLI (`claude -p`): no
API key, no extra dependency, one call per run. Only the *text* transcript is
sent to the provider — the same privacy boundary as `summarize`; audio never
leaves the box. Overrides follow the usual `flag > env > default` rule:

- `--provider` / `SCRIBE_RECONCILE_PROVIDER` — backend (default `claude-code`).
- `--model` / `SCRIBE_RECONCILE_MODEL` — backend model (default: the backend's own).
- `--prompt` (literal text) / `SCRIBE_RECONCILE_PROMPT` (path to a prompt file).

Ordering and staleness: run `reconcile` *after* `diarize`, and if you already
ran `summarize`, re-run it afterwards so the summary sees the merged labels.
Re-running `diarize` restores the acoustic labels — the intended reset path —
clearing the `reconciled` marker and leaving `reconciliation.json` orphaned
until you reconcile again; re-running `transcribe` orphans the diarize and
reconcile artifacts both.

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

## Serve (dictation side door)

Not a pipeline stage — a way to lend the transcribe engine to other programs.
`scribe serve` keeps one faster-whisper model resident and answers
`POST /v1/audio/transcriptions` (OpenAI Whisper API shape: multipart `file`,
optional `language`/`prompt`/`response_format`; returns `{"text": ...}`) plus
`GET /health`. Loopback only (`127.0.0.1:9977`), no auth, stdlib `http.server`
— adds no dependency.

```bash
python -m scribe serve                    # model `base`, port 9977
python -m scribe serve --model small      # accuracy over latency
SCRIBE_SERVE_MODEL=base SCRIBE_SERVE_PORT=9977 python -m scribe serve
curl -F file=@clip.wav -F language=auto localhost:9977/v1/audio/transcriptions
```

Why it exists: push-to-talk dictation tools (voxtype's `[whisper] mode =
"remote"` on this box) bundle whisper.cpp, which on this CPU took **28 s** for a
7.5 s clip; the resident CTranslate2 `base` model answers the same clip in
**1.1 s** (language pinned) / **1.7 s** (auto-detect). `language=auto` or no
field → per-clip detection (PT/EN mixed works); pinning `en`/`pt` saves ~0.6 s.
The `model` form field is ignored — one model, chosen at startup. Run it as a
systemd user unit (`scribe-serve` in the NixOS home config) so it is always warm.

## Dictate (live-preview push-to-talk, in progress)

Goal: hold a key, see a rough preview typed into the focused input while
speaking, and have it rewritten in place to the final transcript on release
(like Claude Code's voice input, but system-wide). Spec:
`~/.claude/plans/2026-11-29-scribe-dictate-live-preview.md`.

Hold the trigger (default **Pause**, read from `/dev/input`, not grabbed; needs
the `input` group), audio from `pw-record`. Every 0.8 s `tiny` (beam 1) re-
transcribes the utterance at temperature 0; it re-decodes once at 0.5 only when
the text looks like a repetition loop (Whisper's compression-ratio check). The
preview is **rewritten live**: it shows the latest pass minus its last word,
and the last 3 shown words may change as later passes revise them (older words
wait for the final; new words are joined to them by content, within 3 words
of where they are expected, so a pass that inserts or merges words does not
duplicate or drop a run). A pass that is empty, shorter than what is shown, or
has no such anchor changes nothing -- except that two passes in a row without an
anchor re-sync the opening words when that erases at most 40 characters. A pass with more than 4.5 words
per second of audio, or a zlib compression ratio above 2.4, is a repetition
loop and is dropped -- this also drops genuinely repetitive speech ("no no no
…") until the pass grows past it; the final is unaffected. Words the keymap
cannot type are hidden from the preview (the final still decides). Past 29 s
the preview decodes only the last 29 s; the slide is detected from the audio,
and new words are joined near the end of the pass by a 2–3-word anchor at most
10 words back (further back after a stall, if the last 3 shown words occur
exactly once), so the preview keeps growing. `--preview-mode calm` (env
`SCRIBE_DICTATE_PREVIEW_MODE`) restores the
older rule: grow only by words two passes agree on, never change shown words.
Replay on the 7-clip corpus (preview typing time charged, `us+intl` guards; load
2.7–7): first word 2.0–4.3 s (median 2.2; calm: 3.2–9.9 s), median 95 % of the
final's words visible at release (calm: 16 %). The cost is a larger release
rewrite, estimated at a median of 6.8 s of typing (calm: 3.8 s). Numbers move with
CPU load. See `docs/research/2026-12-09-dictate-preview-freeze.md`.
On release, the clip goes through `scribe serve`'s own transcribe
path (`base`, beam 5, VAD), so the final text matches `serve` exactly, and the
preview is rewritten into it (minimal backspace-and-type diff). No text is ever
logged — counts and a 12-char digest only.

Slice 2 types through one long-lived `dotool` (on `PATH` or
`SCRIBE_DICTATE_DOTOOL`; needs the `uinput` group), in short chunks (text ≤8
chars, about a word; backspaces ≤4) with dotool's timing pinned, waiting each
chunk's estimated typing time before the next.

Typing mode refuses to start unless:

- the dotool keymap is named and supported: `DOTOOL_XKB_LAYOUT=us`, optionally
  with `DOTOOL_XKB_VARIANT=intl` (`XKB_DEFAULT_*` also work). It must match the
  desktop layout (`us+intl` here), or apostrophes and accents drift. Other
  layouts are refused, not guessed;
- voxtype is not active (`systemctl --user is-active voxtype`; one typist). If
  systemctl is missing, it logs a warning and continues;
- dotool survives its startup. If it dies (no `uinput` access, bad keymap), its
  own message is shown and scribe exits.

Guards while typing, because nothing is grabbed yet:

- the trigger must not be a modifier;
- before every chunk, output waits while Ctrl/Shift/Alt/Super is held — no
  timeout; the wait ends early only on taint, on release (previews) or on exit.
  If the key state cannot be read, the utterance is tainted (fail closed);
- any other key pressed or auto-repeating, from press until the final rewrite
  has finished typing, **taints** the utterance: no more edits, text left as
  typed so far (log `tainted=1`). A modifier pressed while a chunk is typing,
  or still down when it ends, taints too;
- text is checked against what the keymap can type (printable ASCII; plus
  common accented Latin letters and curly quotes `‘ ’ “ ”` on `us+intl`).
  Before the check, typed text is folded: en/em dash `– —` → `-`, ellipsis
  `…` → `...` (both keymaps; logs and the digest keep the original). An
  untypable *preview* is skipped; an untypable *final* taints instead of
  being sent;
- Caps Lock on (LED read from the keyboard) taints before anything is typed:
  it would invert the case of every letter, and switching it off is itself a
  key press that taints;
- dotool's stderr is shown verbatim only until the first `type` command; after
  that it is only counted (`dotool warning (n)`), and an "impossible
  character" warning taints;
- on exit (Ctrl-C) the active utterance is tainted (no final rewrite), capture
  is stopped, and workers are joined before dotool is closed.

Known limits until the slice-3 grab:

- **In-flight chunks.** A chunk already handed to dotool cannot be recalled.
  Up to 8 characters per in-flight chunk (up to 16 key presses with dead-key
  accents, ≈0.1–0.2 s) or 4 backspaces can still land after a key press, taint
  or release, including into a window you just switched to by keyboard. dotool
  has no delivery acknowledgement, so if dotool stalls, queued chunks can still
  land after a key press. Taint stops everything not yet handed to dotool.
  Slice 3 (grab) removes this. Accepted by the owner for slice 2
  (2026-12-09), as is the dash/ellipsis folding above.
- **Mouse focus changes are not detected.** Don't click elsewhere while
  dictating.
- **Only keyboards that have the trigger key are watched.** Keys and modifiers
  on a second keyboard without Pause neither taint nor hold the gate.

```bash
DOTOOL_XKB_LAYOUT=us DOTOOL_XKB_VARIANT=intl \
  nix shell nixpkgs#dotool -c python -m scribe dictate        # hold Pause, en, tiny -> base
python -m scribe dictate --dry-run                             # log ops as counts, type nothing
python -m scribe dictate --dry-run --save-clips recordings/dictate-test   # private audio
```

On laptops where Pause is a firmware pulse that cannot be held (Dell XPS: Fn+B),
use `--key F8` with Fn-lock on.

Slice 1 measured on 4 real clips (3–22 s): preview pass 0.37–0.58 s warm (first
~1.8 s; now warmed at load), final latency 1.0–2.9 s, final text hash-identical
to `scribe serve` 4/4. The keyboard grab (Right Ctrl) and the systemd unit come
in later slices.

Offline replay (developer tool): `python -m scribe.dictate_replay <clip.wav>`
feeds a saved clip through the real preview/final logic in simulated real time
and prints counts only (words shown over time, freezes, pass and final times;
`--reference-model large-v3` adds final WER). Use it on `--save-clips` output to
tune the preview without dictating. Findings:
`docs/research/2026-12-09-dictate-preview-freeze.md`.

## Roadmap → "our own bot"

The pipeline (capture → transcribe → summarize) works end to end. Next:

1. **more backends** — a local Ollama provider for fully-offline summaries
   (privacy over speed/quality), an Anthropic-SDK provider for streaming/control.
2. **glue** — calendar trigger, auto start/stop on meeting-app audio, notes
   written to the knowledge base.

## Hardware reality (this box: i7-8565U, no GPU)

All inference is CPU. `small` keeps roughly real-time pace for transcription
(batch, after the meeting); local summaries with a 3B/7B model run in minutes.
Hybrid path (local capture/transcribe/diarize → cloud LLM stages) is the
pragmatic default.

## Requirements

- Linux + PipeWire (`pw-record`, `pw-dump` — ship with PipeWire).
- [mise](https://mise.jdx.dev) for tasks + env (uses system Python 3.13).
- `faster-whisper` for transcribe, `sherpa-onnx` + `soundfile` for diarize
  (installed via `mise run dev`).
- The `claude` CLI ([Claude Code](https://www.claude.com/product/claude-code)) for the
  default **summarize and reconcile** backends; optionally Ollama / an API key for
  other backends later.
