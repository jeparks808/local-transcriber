"""GPU end-to-end self-test (about 40 seconds).

    .venv\\Scripts\\python.exe tests\\test_gpu.py            # full pipeline incl. speaker labels
    .venv\\Scripts\\python.exe tests\\test_gpu.py --no-diarize

Transcribes the bundled 58-second recording of two people with large-v3 on the GPU and checks
that the GPU was really used, that both voices were separated, and that every export exists.
It also exercises automatic recovery from a (simulated) CUDA out-of-memory error.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.sample import AUDIO, BOUNDS, TURNS, likeness  # noqa: E402

diarize = "--no-diarize" not in sys.argv

passed = failed = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global passed, failed
    passed, failed = passed + bool(condition), failed + (not condition)
    print(f"  {'ok  ' if condition else 'FAIL'}  {name}  {'' if condition else detail}")


def run(job: dict, env_extra: dict) -> dict:
    tmp = Path(job["output_dir"])
    job_file = tmp / "job.json"
    job_file.write_text(json.dumps(job), encoding="utf-8")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", **env_extra)
    p = subprocess.run([sys.executable, "-m", "app.runner", str(job_file)], cwd=ROOT, env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    events = [json.loads(line[8:]) for line in p.stdout.splitlines() if line.startswith("@@EVENT ")]
    final = next((e for e in reversed(events) if e["event"] in ("done", "error")), None)
    if final is None:
        print(p.stderr[-2000:])
        raise SystemExit("worker produced no result")
    final["_events"] = events
    return final


tmp = Path(tempfile.mkdtemp(prefix="transcriber_gpu_test_"))
try:
    print("1. full pipeline on the GPU")
    base = {"input_path": str(AUDIO), "output_dir": str(tmp), "model": "large-v3", "language": "en",
            "device": "cuda", "compute_type": "int8_float16", "batch_size": 4, "diarize": diarize,
            "num_speakers": 2 if diarize else None}
    r = run(base, {})
    check("pipeline finished", r.get("ok") is True, str(r.get("error")))
    if r.get("ok"):
        st = r["stats"]
        g = st["gpu"]["stages"]
        check("ran on CUDA", st["effective_settings"].get("device") == "cuda", str(st["effective_settings"]))
        check("GPU was busy while transcribing (peak >= 50%)", g["transcribe"]["peak_util_pct"] >= 50,
              str(g["transcribe"]))
        check("VRAM rose while transcribing (>= 1.5 GB over idle)",
              g["transcribe"]["peak_vram_above_baseline_mb"] >= 1500, str(g["transcribe"]))
        check("VRAM stayed below the 8 GB card's limit", g["overall"]["peak_vram_mb"] < 0.94 * st["gpu"]["total_vram_mb"],
              str(g["overall"]))
        check("no recovery was needed", st["recoveries"] == [], str(st["recoveries"]))
        doc = json.loads(Path(r["json"]).read_text(encoding="utf-8"))
        text = " ".join(t["text"] for t in doc["turns"])
        for phrase in ("country house", "cleared up afterwards", "Belgrave Square", "considerably advanced in years",
                       "guarantee of respectability"):
            check(f"heard: {phrase!r}", phrase.lower() in text.lower())
        check("the text matches the published play (word-sequence similarity of at least 0.90)", likeness(text, " ".join(TURNS)) >= 0.9,
              f"{likeness(text, ' '.join(TURNS)):.3f}")
        check("word-level timestamps present", st["word_count"] > 140 and all(
            "start" in w for t in doc["turns"] for w in t["words"]), str(st["word_count"]))
        check("all four exports written", all(Path(r["outputs"][f]).exists() for f in ("txt", "md", "json", "srt")))
        if diarize:
            check("speaker labels produced", not r.get("diarize_error"), str(r.get("diarize_error"))[:200])
            if not r.get("diarize_error"):
                turns = doc["turns"]
                check("two speakers found", len(doc["speaker_order"]) == 2, str(doc["speaker_order"]))
                check("six alternating turns", len(turns) == 6 and all(
                    a["speaker"] != b["speaker"] for a, b in zip(turns, turns[1:])), str([t["speaker"] for t in turns]))
                check("speaker changes land on the real voice changes (within 0.7 s)",
                      len(turns) == 6 and all(abs(t["start"] - b) < 0.7 for t, b in zip(turns, BOUNDS)),
                      str([t["start"] for t in turns]))
                check("each speaker has their own lines", len(turns) == 6 and all(
                    likeness(t["text"], line) >= 0.85 for t, line in zip(turns, TURNS)))
                check("GPU used for diarization", g.get("diarize", {}).get("peak_util_pct", 0) >= 20, str(g.get("diarize")))
                check("sample clips for both speakers", all(len(s["samples"]) >= 1 for s in r["speakers"].values()))
        print(f"     {st['audio_duration_sec']}s audio in {st['wall_time_sec']}s wall "
              f"({st['speed_x_realtime']}x real time); stages {st['stage_seconds']}")
        print(f"     peak VRAM {g['overall']['peak_vram_mb']} MiB, peak GPU load {g['overall']['peak_util_pct']}%")

    print("2. automatic recovery from CUDA out-of-memory (simulated twice)")
    r2 = run({**base, "diarize": False, "num_speakers": None, "formats": ["json"]}, {"TRANSCRIBER_TEST_FAKE_OOM": "2"})
    check("finished despite two OOM errors", r2.get("ok") is True, str(r2.get("error")))
    if r2.get("ok"):
        rec = r2["stats"]["recoveries"]
        check("two recoveries logged", len(rec) == 2, str(rec))
        check("batch size stepped 4 -> 2 -> 1", r2["stats"]["effective_settings"].get("batch_size") == 1,
              str(r2["stats"]["effective_settings"]))
        check("stayed on the GPU", r2["stats"]["effective_settings"].get("device") == "cuda")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
