# Agent instructions — scribe

Instructions for AI agents (and humans) working in this repo.

## Git workflow

- **Commit directly on `main` and push. Never open pull requests for this repo**
  (explicit owner preference, 2026-07-28 — overrides any global draft-PR convention).
- Conventional scoped commit messages (`feat(diarize): …`, `docs(readme): …`).

## Project shape

- Pipeline stages: `capture → transcribe → diarize (optional) → reconcile (optional)
  → summarize`; one module
  per stage in `scribe/`, CLI wiring in `scribe/__main__.py` (`cmd_*` handler +
  subparser per stage, module error → `sys.exit(str(e))`).
- Repo idioms: plain functions; one `<Stage>Error(RuntimeError)` per module;
  `flag > env > default` resolvers where an **empty env var counts as unset**;
  `_latest_meeting()` deliberately duplicated per module; heavy deps lazy-imported
  inside a single seam function per module so the default suite is dependency-free;
  progress to stderr, output path to stdout; source stays py3.9-compatible
  (pyproject floor) even though the dev venv runs 3.13.

## Testing & gates

- `mise run test` — stdlib-only unittest; must pass with zero third-party packages
  importable (engine access mocked at the seam functions).
- `mise run test-e2e` — opt-in real-audio suites (`SCRIBE_E2E=1`); network on first run.
- Never write test artifacts into `tests/fixtures/` (un-gitignored); cache downloads
  under `models/`.
- `mise run lint` (ruff) and `mise run typecheck` (pyright) must stay clean.

## Caches & private data

- `models/` (`SCRIBE_MODELS_DIR`) and `recordings/` (`SCRIBE_RECORDINGS_DIR`) are
  gitignored. Recordings are **private meeting data**: never commit them and never
  paste transcript/segment content into reports, commits, or issues — structural
  stats (counts, durations, labels) only.

## Diarize tuning knowledge (empirical, 2026-07-28, real recordings)

- `--threshold` applies in **auto mode only**; `--speakers N` fixes the cluster count
  and silently ignores it.
- On a real 2-remote-speaker meeting (compressed VoIP audio): threshold **0.5**
  separated the speakers (~78/22 split); the **0.65 default over-merged** them into
  one cluster; forced `--speakers 2` collapsed them too (97/3). Prefer auto mode +
  threshold tuning over forced counts on this kind of audio; re-runs are cheap by
  design (no re-transcription). Full evidence:
  `docs/research/2026-07-28-speaker-diarization-cpu-options.md`.
- **Composed strategy with `reconcile` (2026-07-29, real 13-min 5-participant
  call):** diarize acoustically at a *low* threshold so it errs toward
  over-splitting, then let `reconcile` merge from conversational evidence — an LLM
  can merge labels but can never split one. Measured: threshold 0.5 → 7 labels;
  `reconcile --speakers 5` → 4 labels, 292 segments and total speaking seconds
  conserved exactly. Caveat: the hint is an upper bound the model may **undershoot**
  (5 hinted, 5 real, 4 returned), and an over-merge is not undoable from within
  reconcile — reset by re-running `diarize`.

## Docs layout

- `docs/` — living topical docs (keep current). `docs/research/` — dated snapshots
  (`YYYY-MM-DD-*.md`), never edited after the fact; supersede with a new dated file
  that links back.
