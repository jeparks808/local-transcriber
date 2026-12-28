"""CPU and memory readings straight from Windows (no extra packages)."""
from __future__ import annotations

import ctypes
import sys
from typing import Optional


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


class _FileTime(ctypes.Structure):
    _fields_ = [("low", ctypes.c_ulong), ("high", ctypes.c_ulong)]

    def value(self) -> int:
        return (self.high << 32) | self.low


class SystemMonitor:
    """Call sample() about once a second: returns CPU % since the previous call and RAM use."""

    def __init__(self):
        self._last: Optional[tuple[int, int]] = None

    def _times(self) -> Optional[tuple[int, int]]:
        idle, kernel, user = _FileTime(), _FileTime(), _FileTime()
        if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            return None
        return idle.value(), kernel.value() + user.value()      # kernel time includes idle time

    def sample(self) -> Optional[dict]:
        if sys.platform != "win32":
            return None
        try:
            now = self._times()
            cpu = None
            if now and self._last:
                idle, total = now[0] - self._last[0], now[1] - self._last[1]
                if total > 0:
                    cpu = max(0.0, min(100.0, 100.0 * (total - idle) / total))
            self._last = now
            mem = _MemoryStatus()
            mem.dwLength = ctypes.sizeof(_MemoryStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
            total_gb = mem.ullTotalPhys / 2**30
            return {"cpu_pct": cpu, "ram_used_gb": total_gb - mem.ullAvailPhys / 2**30, "ram_total_gb": total_gb}
        except Exception:
            return None
