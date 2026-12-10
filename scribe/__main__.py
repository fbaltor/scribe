"""scribe CLI.

  scribe capture [out_dir]   record meeting audio (works today)
  scribe transcribe [target] faster-whisper transcription of a meeting dir
                             (per-track + merged) or a single audio file
  scribe diarize    [dir]    split 'Them' into 'Them 1..N' speakers (sherpa-onnx, CPU)
  scribe reconcile  [dir]    LLM-merge over-split 'Them N' labels (optional)
  scribe summarize  [dir]    LLM summary of the transcript (default: Claude Code CLI)
  scribe serve               local OpenAI-compatible speech-to-text HTTP server (dictation)
  scribe dictate             push-to-talk with live preview typed via dotool (hold Pause)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import capture as capture_mod
from . import diarize as diarize_mod
from . import dictate as dictate_mod
from . import reconcile as reconcile_mod
from . import serve as serve_mod
from . import summarize as summarize_mod
from . import transcribe as transcribe_mod


def cmd_capture(args: argparse.Namespace) -> None:
    try:
        capture_mod.capture(args.out)
    except capture_mod.CaptureError as e:
        sys.exit(str(e))


def cmd_transcribe(args: argparse.Namespace) -> None:
    try:
        out = transcribe_mod.transcribe(args.target, model=args.model, language=args.language)
        print(out)
    except transcribe_mod.TranscribeError as e:
        sys.exit(str(e))


def cmd_diarize(args: argparse.Namespace) -> None:
    try:
        out = diarize_mod.diarize(args.dir, speakers=args.speakers, threshold=args.threshold)
        print(out)
    except diarize_mod.DiarizeError as e:
        sys.exit(str(e))


def cmd_reconcile(args: argparse.Namespace) -> None:
    try:
        out = reconcile_mod.reconcile(
            args.dir, speakers=args.speakers, provider=args.provider,
            model=args.model, prompt=args.prompt,
        )
        print(out)
    except reconcile_mod.ReconcileError as e:
        sys.exit(str(e))


def cmd_summarize(args: argparse.Namespace) -> None:
    try:
        out = summarize_mod.summarize(
            args.dir, provider=args.provider, model=args.model, prompt=args.prompt
        )
        print(out)
    except summarize_mod.SummarizeError as e:
        sys.exit(str(e))


def cmd_serve(args: argparse.Namespace) -> None:
    try:
        serve_mod.serve(host=args.host, port=args.port, model=args.model)
    except serve_mod.ServeError as e:
        sys.exit(str(e))


def cmd_dictate(args: argparse.Namespace) -> None:
    try:
        dictate_mod.dictate(
            dry_run=args.dry_run, preview_model=args.preview_model,
            final_model=args.final_model, key=args.key, language=args.language,
            interval=args.interval, save_clips=args.save_clips,
            preview_mode=args.preview_mode,
        )
    except dictate_mod.DictateError as e:
        sys.exit(str(e))


def main() -> None:
    p = argparse.ArgumentParser(
        prog="scribe",
        description="Local, bot-free meeting note-taker. No bot joins the call; "
                    "audio is captured on-device for later transcription + summary.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("capture", help="record meeting audio (follows default device live)")
    c.add_argument("out", nargs="?", default=None,
                   help="output dir (default: recordings/<timestamp> inside the repo)")
    c.set_defaults(func=cmd_capture)

    t = sub.add_parser("transcribe",
                       help="transcribe a meeting dir or a single audio file (faster-whisper)")
    t.add_argument("target", nargs="?", default=None,
                   help="audio file e.g. a voice note, or meeting dir with "
                        "mic.wav/remote.wav (default: latest recording)")
    t.add_argument("--model", default=None,
                   help="whisper model (default: small; env SCRIBE_WHISPER_MODEL)")
    t.add_argument("--language", default=None,
                   help="force language e.g. pt/en (default: auto-detect; env SCRIBE_WHISPER_LANG)")
    t.set_defaults(func=cmd_transcribe)

    d = sub.add_parser("diarize",
                       help="split 'Them' into 'Them 1..N' speakers (sherpa-onnx, CPU)")
    d.add_argument("dir", nargs="?", default=None,
                   help="meeting dir with remote.wav + mic.json/remote.json "
                        "(default: latest recording)")
    d.add_argument("--speakers", type=int, default=None,
                   help="known number of remote speakers (default: auto-detect)")
    d.add_argument("--threshold", type=float, default=None,
                   help="clustering threshold (auto mode only; ignored with "
                        "--speakers): larger = fewer speakers "
                        "(default: 0.65; env SCRIBE_DIARIZE_THRESHOLD)")
    d.set_defaults(func=cmd_diarize)

    r = sub.add_parser("reconcile",
                       help="LLM-merge over-split 'Them N' labels (default: Claude Code CLI)")
    r.add_argument("dir", nargs="?", default=None,
                   help="meeting dir with a diarized transcript.json "
                        "(default: latest recording)")
    r.add_argument("--speakers", type=int, default=None,
                   help="upper bound on real remote speakers (hint passed to the LLM, "
                        "not a forced count)")
    r.add_argument("--provider", default=None,
                   help="reconcile backend (default: claude-code; env SCRIBE_RECONCILE_PROVIDER)")
    r.add_argument("--model", default=None,
                   help="provider model (default: provider's own; env SCRIBE_RECONCILE_MODEL)")
    r.add_argument("--prompt", default=None,
                   help="override prompt text (env SCRIBE_RECONCILE_PROMPT = path to a "
                        "prompt file)")
    r.set_defaults(func=cmd_reconcile)

    s = sub.add_parser("summarize",
                       help="summarize a transcript into summary.md (default: Claude Code CLI)")
    s.add_argument("dir", nargs="?", default=None,
                   help="meeting dir with transcript.txt (default: latest recording)")
    s.add_argument("--provider", default=None,
                   help="summary backend (default: claude-code; env SCRIBE_SUMMARY_PROVIDER)")
    s.add_argument("--model", default=None,
                   help="provider model (default: provider's own; env SCRIBE_SUMMARY_MODEL)")
    s.add_argument("--prompt", default=None,
                   help="override prompt text (env SCRIBE_SUMMARY_PROMPT = path to a prompt file)")
    s.set_defaults(func=cmd_summarize)

    v = sub.add_parser("serve",
                       help="serve POST /v1/audio/transcriptions (OpenAI-compatible) for dictation")
    v.add_argument("--host", default=serve_mod.DEFAULT_HOST,
                   help=f"bind address (default: {serve_mod.DEFAULT_HOST}, loopback only)")
    v.add_argument("--port", type=int, default=None,
                   help=f"port (default: {serve_mod.DEFAULT_PORT}; env SCRIBE_SERVE_PORT)")
    v.add_argument("--model", default=None,
                   help=f"faster-whisper model (default: {serve_mod.DEFAULT_MODEL}; "
                        "env SCRIBE_SERVE_MODEL)")
    v.set_defaults(func=cmd_serve)

    dd = sub.add_parser("dictate",
                        help="push-to-talk dictation with live preview, typed via dotool")
    dd.add_argument("--dry-run", action="store_true",
                    help="log rewrite ops as counts; type nothing")
    dd.add_argument("--preview-model", default=None,
                    help=f"fast preview model (default: {dictate_mod.DEFAULT_PREVIEW_MODEL}; "
                         "env SCRIBE_DICTATE_PREVIEW_MODEL)")
    dd.add_argument("--final-model", default=None,
                    help=f"final model (default: {dictate_mod.DEFAULT_FINAL_MODEL}; "
                         "env SCRIBE_DICTATE_FINAL_MODEL)")
    dd.add_argument("--key", default=None,
                    help=f"hold-to-talk key (default: {dictate_mod.DEFAULT_KEY}; "
                         f"one of {', '.join(sorted(dictate_mod.KEY_CODES))}; "
                         "env SCRIBE_DICTATE_KEY)")
    dd.add_argument("--language", default=None,
                    help=f"language or 'auto' (default: {dictate_mod.DEFAULT_LANGUAGE}; "
                         "env SCRIBE_DICTATE_LANGUAGE)")
    dd.add_argument("--interval", type=float, default=None,
                    help="seconds between preview passes "
                         f"(default: {dictate_mod.DEFAULT_INTERVAL}; env SCRIBE_DICTATE_INTERVAL)")
    dd.add_argument("--preview-mode", default=None, choices=sorted(dictate_mod.PREVIEW_MODES),
                    help=f"revise: live rewrite of the last {dictate_mod.REVISE_WINDOW} words "
                         "(default); calm: grow only by words two passes agree on "
                         "(env SCRIBE_DICTATE_PREVIEW_MODE)")
    dd.add_argument("--save-clips", type=Path, default=None, metavar="DIR",
                    help="save each clip as WAV (private audio: keep it under a gitignored dir)")
    dd.set_defaults(func=cmd_dictate)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
