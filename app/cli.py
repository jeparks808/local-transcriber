"""Command-line interface (the graphical app is the normal way in; this is for scripting).

    python -m app.cli transcribe "recording.m4a" --speakers 2
    python -m app.cli rename "output\\name\\name.json" SPEAKER_00=Alex SPEAKER_01=Sam
    python -m app.cli doctor
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import COMPUTE_TYPES, EXPORT_FORMATS, OUTPUT_DIR, JobConfig


def _printer():
    state = {"stage": None, "t": 0.0}

    def emit(event: dict) -> None:
        kind = event.get("event")
        if kind == "stage":
            if event["status"] == "start":
                state["stage"] = event["stage"]
                print(f"[{time.strftime('%H:%M:%S')}] {event['stage']} ...", flush=True)
            else:
                print(f"[{time.strftime('%H:%M:%S')}] {event['stage']} done in {event.get('seconds', 0):.1f}s", flush=True)
        elif kind == "progress":
            if time.time() - state["t"] >= 5 or event["pct"] >= 100:
                state["t"] = time.time()
                print(f"    {event['stage']}: {event['pct']:.0f}%", flush=True)
        elif kind in ("warning", "log"):
            print(f"    {'WARNING: ' if kind == 'warning' else ''}{event['message']}", flush=True)
        elif kind == "recovery":
            print(f"    RECOVERY ({event['reason']}): {event['action']}", flush=True)
        elif kind == "audio":
            print(f"    audio length: {event['duration_sec']:.1f}s", flush=True)

    return emit


def cmd_transcribe(args) -> int:
    from .runner import run_job

    names = dict(pair.split("=", 1) for pair in (args.name or []))
    cfg = JobConfig(
        input_path=str(Path(args.file).resolve()), output_dir=str(Path(args.output_dir).resolve()),
        model=args.model, language=None if args.language == "auto" else args.language,
        device=args.device, compute_type=args.compute_type, batch_size=args.batch_size,
        beam_size=args.beam_size, verbatim=args.verbatim, vocabulary=args.vocabulary or "",
        verify=not args.no_verify, align=not args.no_align, diarize=not args.no_diarize, num_speakers=args.speakers,
        min_speakers=args.min_speakers, max_speakers=args.max_speakers, speaker_names=names,
        formats=args.formats.split(","), unload_between_stages=not args.keep_models,
    )
    result = run_job(cfg, _printer())
    if not result["ok"]:
        print("\nFAILED: " + result["error"], file=sys.stderr)
        print("Log: " + result["log"], file=sys.stderr)
        return 1
    stats = result["stats"]
    print("\nDone.")
    print(f"  audio {stats['audio_duration_sec']:.1f}s, wall time {stats['wall_time_sec']:.1f}s "
          f"({stats['speed_x_realtime']}x real time, RTF {stats['realtime_factor']})")
    print("  stage seconds: " + json.dumps(stats["stage_seconds"]))
    gpu = stats.get("gpu", {})
    for stage, s in gpu.get("stages", {}).items():
        if stage not in ("idle",):
            print(f"  gpu[{stage}]: peak util {s['peak_util_pct']}%, mean util {s['mean_util_pct']}%, "
                  f"peak VRAM {s['peak_vram_mb']} MiB (+{s['peak_vram_above_baseline_mb']} over baseline)")
    for label in result["speaker_order"]:
        sp = result["speakers"][label]
        print(f"  {label}: {sp['name'] or sp['display']} - {sp['talk_time_sec']:.0f}s speech, {sp['word_count']} words")
    for fmt, path in result["outputs"].items():
        print(f"  {fmt}: {path}")
    print("  log: " + result["log"])
    return 0


def cmd_rename(args) -> int:
    from .runner import rename_speakers

    names = dict(pair.split("=", 1) for pair in args.names)
    for fmt, path in rename_speakers(Path(args.json), names).items():
        print(f"{fmt}: {path}")
    return 0


def cmd_doctor(args) -> int:
    from .diagnostics import run_diagnostics

    report = run_diagnostics()
    print(report["text"])
    return 0 if report["ok"] else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.cli", description="Local transcription")
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("transcribe", help="transcribe one audio or video file")
    t.add_argument("file")
    t.add_argument("-o", "--output-dir", default=str(OUTPUT_DIR))
    t.add_argument("--model", default="large-v3")
    t.add_argument("--language", default="en", help="language code, or 'auto'")
    t.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    t.add_argument("--compute-type", default="int8_float16", choices=COMPUTE_TYPES)
    t.add_argument("--batch-size", type=int, default=4)
    t.add_argument("--beam-size", type=int, default=5)
    t.add_argument("--speakers", type=int, default=None, help="exact number of speakers")
    t.add_argument("--min-speakers", type=int, default=None)
    t.add_argument("--max-speakers", type=int, default=None)
    t.add_argument("--name", action="append", help="SPEAKER_00=Alex (repeatable)")
    t.add_argument("--vocabulary", default="", help="names / jargon to help spelling")
    t.add_argument("--formats", default=",".join(EXPORT_FORMATS))
    t.add_argument("--verbatim", action="store_true", help="hint Whisper to keep filler words (off by default: hints can make it skip speech)")
    t.add_argument("--no-verify", action="store_true",
                   help="skip the second (unprompted) pass that restores skipped speech; faster, less safe")
    t.add_argument("--no-align", action="store_true")
    t.add_argument("--no-diarize", action="store_true")
    t.add_argument("--keep-models", action="store_true", help="do not free GPU memory between stages")
    t.set_defaults(func=cmd_transcribe)

    r = sub.add_parser("rename", help="apply speaker names to an existing transcript")
    r.add_argument("json")
    r.add_argument("names", nargs="+", help="SPEAKER_00=Alex SPEAKER_01=Sam")
    r.set_defaults(func=cmd_rename)

    d = sub.add_parser("doctor", help="check the installation")
    d.set_defaults(func=cmd_doctor)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
