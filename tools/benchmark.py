"""Measure this computer's speed on the bundled recording of two people (NVIDIA GPU, about 3 minutes).

    .venv\\Scripts\\python.exe tools\\benchmark.py [--runs 3] [--json results.json]

Each run is a new worker process, started the way the application starts one, that transcribes three
files with the default settings and two speakers:
  new worker   the 58-second recording, including loading the AI libraries
  warm         the same recording again in the same worker: libraries loaded, models loaded afresh
  looped       the recording repeated six times (5 min 47 s), where fixed costs weigh less
Prints a Markdown table of medians with the range. Close other programs that use the GPU first.
The report names the hardware and versions only: no computer name, user name or path.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "tests" / "data" / "public domain interview.m4a"
CASES = ("new worker", "warm", "looped")
ROWS = {"Recording length (s)": lambda s: s["audio_duration_sec"], "Total time (s)": lambda s: s["wall_time_sec"],
        "Loading AI libraries (s)": lambda s: s["stage_seconds"]["startup"],
        "Transcription, with model loading (s)": lambda s: s["stage_seconds"]["transcribe"],
        "Word alignment (s)": lambda s: s["stage_seconds"]["align"],
        "Speaker detection (s)": lambda s: s["stage_seconds"]["diarize"],
        "Speed (x real time)": lambda s: s["audio_duration_sec"] / s["wall_time_sec"],
        "Peak GPU memory, whole card (MiB)": lambda s: s["gpu"]["stages"]["overall"]["peak_vram_mb"],
        "Peak GPU memory above idle (MiB)": lambda s: s["gpu"]["stages"]["overall"]["peak_vram_above_baseline_mb"]}


def output(*command: str) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def machine() -> dict:
    cpu = output("powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name") or platform.machine()
    ram = output("powershell", "-NoProfile", "-Command",
                 "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)")
    gpu = output("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader")
    torch = version("torch")
    return {"System": platform.platform(terse=True), "CPU": cpu, "RAM (GB)": ram, "GPU, memory, driver": gpu,
            "Python": platform.python_version(), "PyTorch / CUDA build": torch, "WhisperX": version("whisperx"),
            "faster-whisper": version("faster-whisper"), "CTranslate2": version("ctranslate2"),
            "pyannote.audio": version("pyannote-audio")}


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure speed on the bundled recording.")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--json", type=Path, help="also save every single measurement here")
    args = parser.parse_args()
    results: dict[str, list[dict]] = {case: [] for case in CASES}
    with tempfile.TemporaryDirectory(prefix="benchmark_") as folder:
        tmp = Path(folder)
        looped = tmp / "looped.m4a"
        subprocess.run(["ffmpeg", "-v", "error", "-stream_loop", "5", "-i", str(SOURCE), "-c", "copy", str(looped)], check=True)
        job_file = tmp / "job.json"
        job_file.write_text(json.dumps({"jobs": [
            {"input_path": str(p), "output_dir": str(tmp / case), "num_speakers": 2}
            for case, p in zip(CASES, (SOURCE, SOURCE, looped))]}), encoding="utf-8")
        for run in range(args.runs):
            p = subprocess.run([sys.executable, "-m", "app.runner", str(job_file)], cwd=ROOT, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
            events = [json.loads(line[8:]) for line in p.stdout.splitlines() if line.startswith("@@EVENT ")]
            done = [e for e in events if e["event"] == "done" and not e.get("diarize_error")]
            if len(done) != len(CASES) or any(e["stats"]["recoveries"] for e in done):
                print(p.stderr[-1500:], file=sys.stderr)
                sys.exit("A run failed or had to recover from low GPU memory, so it would not be a fair measurement.")
            for case, event in zip(CASES, done):
                results[case].append(event["stats"])
            print(f"run {run + 1} of {args.runs}: " + ", ".join(
                f"{case} {e['stats']['wall_time_sec']:.1f} s" for case, e in zip(CASES, done)), file=sys.stderr, flush=True)
    info = machine()
    print("\n".join(f"- {k}: {v}" for k, v in info.items()))
    print("- Settings: " + json.dumps(results["warm"][0]["effective_settings"]))
    print(f"\nMedian of {args.runs} runs (lowest - highest)\n\n| | " + " | ".join(CASES) + " |\n|---|" + "---|" * len(CASES))
    for label, pick in ROWS.items():
        cells = []
        for case in CASES:
            values = [float(pick(s)) for s in results[case]]
            digits = 0 if "MiB" in label else 1
            cell = f"{statistics.median(values):.{digits}f}"
            if max(values) - min(values) >= 0.05:
                cell += f" ({min(values):.{digits}f} - {max(values):.{digits}f})"
            cells.append(cell)
        print(f"| {label} | " + " | ".join(cells) + " |")
    if args.json:
        args.json.write_text(json.dumps({"machine": info, "results": results}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
