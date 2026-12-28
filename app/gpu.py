"""GPU utilisation / VRAM sampling via nvidia-smi (no extra Python dependencies)."""
from __future__ import annotations

import ctypes
import logging
import shutil
import subprocess
import sys
import threading
import time
from typing import Callable, Optional

log = logging.getLogger("transcriber.gpu")
_QUERY = "utilization.gpu,memory.used,memory.total,temperature.gpu"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_job = None                  # a Windows job object; it closes, and ends what is in it, when this process ends


def _end_with_this_process(proc: subprocess.Popen) -> None:
    """Make Windows end `proc` when this process ends, however that happens. Cancel kills the worker,
    which then has no chance to stop its nvidia-smi: it would go on reading the GPU for ever."""
    global _job
    if sys.platform != "win32":
        return
    size, dword, big = ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int64

    class Limits(ctypes.Structure):          # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        _fields_ = [("process_time", big), ("job_time", big), ("flags", dword), ("min_set", size), ("max_set", size),
                    ("processes", dword), ("affinity", size), ("priority", dword), ("scheduling", dword),
                    ("io", ctypes.c_uint64 * 6), ("process_memory", size), ("job_memory", size),
                    ("peak_process", size), ("peak_job", size)]

    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.restype = ctypes.c_void_p
        kernel.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, dword]
        kernel.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        if _job is None:
            job, limits = kernel.CreateJobObjectW(None, None), Limits(flags=0x2000)      # KILL_ON_JOB_CLOSE
            if not job or not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
                raise ctypes.WinError(ctypes.get_last_error())
            _job = job
        if not kernel.AssignProcessToJobObject(_job, int(proc._handle)):  # type: ignore[attr-defined]
            raise ctypes.WinError(ctypes.get_last_error())
    except Exception as exc:                 # the readings work without it
        log.warning("nvidia-smi is not tied to this process: %s", exc)


def _parse(line: str) -> Optional[dict]:
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 4:
        return None
    try:
        return {
            "util": float(parts[0]),
            "mem_used": float(parts[1]),
            "mem_total": float(parts[2]),
            "temp": float(parts[3]),
            "t": time.time(),
        }
    except ValueError:
        return None


def gpu_snapshot() -> Optional[dict]:
    """One-off reading; None when no NVIDIA GPU / driver is available."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, f"--query-gpu={_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, creationflags=_NO_WINDOW,
        ).stdout.strip().splitlines()
        return _parse(out[0]) if out else None
    except Exception:
        return None


class GpuMonitor:
    """Continuously samples the GPU and keeps per-stage peak / mean statistics.

    VRAM is the whole-GPU figure (Windows does not report per-process VRAM), so the
    baseline taken at start-up is stored to separate our usage from the desktop's.
    """

    def __init__(self, interval_ms: int = 500, on_sample: Optional[Callable[[dict], None]] = None,
                 pressure_fraction: float = 0.94):
        self.interval_ms = interval_ms
        self.on_sample = on_sample
        # Consecutive samples with VRAM at/above this fraction of the card. On Windows a full
        # card does not fail: the driver spills into shared system RAM and everything crawls.
        self.pressure_fraction = pressure_fraction
        self.pressure_streak = 0
        self.baseline: Optional[dict] = None
        self.latest: Optional[dict] = None
        self._stage = "idle"
        self._stats: dict[str, dict] = {}
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    def start(self) -> bool:
        exe = shutil.which("nvidia-smi")
        if not exe:
            return False
        self.baseline = gpu_snapshot()
        try:
            self._proc = subprocess.Popen(
                [exe, f"--query-gpu={_QUERY}", "--format=csv,noheader,nounits", "-lms", str(self.interval_ms)],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, creationflags=_NO_WINDOW,
            )
        except Exception:
            return False
        _end_with_this_process(self._proc)
        self._thread = threading.Thread(target=self._reader, name="gpu-monitor", daemon=True)
        self._thread.start()
        return True

    def _reader(self) -> None:
        assert self._proc and self._proc.stdout
        for line in self._proc.stdout:
            sample = _parse(line)
            if not sample:
                continue
            with self._lock:
                self.latest = sample
                if sample["mem_total"] and sample["mem_used"] >= self.pressure_fraction * sample["mem_total"]:
                    self.pressure_streak += 1
                else:
                    self.pressure_streak = 0
                for key in (self._stage, "overall"):
                    s = self._stats.setdefault(
                        key, {"peak_vram_mb": 0.0, "peak_util": 0.0, "util_sum": 0.0, "samples": 0, "busy_samples": 0}
                    )
                    s["peak_vram_mb"] = max(s["peak_vram_mb"], sample["mem_used"])
                    s["peak_util"] = max(s["peak_util"], sample["util"])
                    s["util_sum"] += sample["util"]
                    s["samples"] += 1
                    if sample["util"] >= 20:
                        s["busy_samples"] += 1
            if self.on_sample:
                try:
                    self.on_sample(sample)
                except Exception:
                    pass

    def mark(self, stage: str) -> None:
        with self._lock:
            self._stage = stage

    def stats(self) -> dict:
        with self._lock:
            out = {}
            base = self.baseline["mem_used"] if self.baseline else 0.0
            for key, s in self._stats.items():
                n = max(s["samples"], 1)
                out[key] = {
                    "peak_vram_mb": round(s["peak_vram_mb"]),
                    "peak_vram_above_baseline_mb": round(max(s["peak_vram_mb"] - base, 0)),
                    "peak_util_pct": round(s["peak_util"]),
                    "mean_util_pct": round(s["util_sum"] / n, 1),
                    "pct_samples_busy": round(100 * s["busy_samples"] / n, 1),
                    "samples": s["samples"],
                }
            return {
                "baseline_vram_mb": round(base),
                "total_vram_mb": round(self.baseline["mem_total"]) if self.baseline else None,
                "stages": out,
            }

    def stop(self) -> None:
        if self._proc:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        self._proc = None
