"""Find where the voice changes in a recording from the sound alone: pauses and voice pitch.

    .venv\\Scripts\\python.exe tools\\speaker_changes.py "tests\\data\\public domain interview.m4a"

Prints every stretch of speech between pauses with its median pitch. It uses no speech or speaker
model, so the times in tests/sample.py can be checked without relying on what they are used to test.
It tells apart voices of clearly different pitch only, as in the bundled recording.
"""
from __future__ import annotations

import subprocess
import sys

import numpy as np

RATE, HOP = 16000, 160                       # 10 ms steps
MIN_PAUSE, MIN_SPEECH = 25, 6                # steps
LOWEST, HIGHEST = 65, 350                    # Hz


def load(path: str) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def speech(x: np.ndarray) -> list[list[int]]:
    """Stretches louder than the background, joined across pauses shorter than a quarter second."""
    steps = len(x) // HOP
    level = 20 * np.log10(np.sqrt((x[:steps * HOP].reshape(steps, HOP) ** 2).mean(axis=1)) + 1e-7)
    level = np.convolve(np.pad(level, 1, "edge"), np.ones(3) / 3, "valid")
    quiet, loud = np.percentile(level, [5, 90])
    on = np.concatenate([[False], level > quiet + 0.3 * (loud - quiet), [False]])
    edges = np.flatnonzero(on[1:] != on[:-1])
    runs: list[list[int]] = []
    for start, end in zip(edges[::2].tolist(), edges[1::2].tolist()):
        if runs and start - runs[-1][1] < MIN_PAUSE:
            runs[-1][1] = end
        elif end - start >= MIN_SPEECH:      # a click or a breath does not begin a new stretch
            runs.append([start, end])
    return runs


def pitch(x: np.ndarray) -> float:
    """Median pitch in Hz of the voiced parts, by autocorrelation; 0 when nothing is voiced."""
    found = []
    for k in range(0, len(x) - 1024, 400):
        window = x[k:k + 1024] * np.hanning(1024)
        r = np.correlate(window, window, "full")[1023:]
        lag = RATE // HIGHEST + int(r[RATE // HIGHEST:RATE // LOWEST].argmax())
        if np.sqrt((window ** 2).mean()) >= 0.01 and r[lag] > 0.45 * r[0]:
            found.append(RATE / lag)
    return float(np.median(found)) if found else 0.0


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    x = load(sys.argv[1])
    print("start    end      pitch")
    for a, b in speech(x):
        print(f"{a * HOP / RATE:6.2f}  {b * HOP / RATE:6.2f}  {pitch(x[a * HOP:b * HOP]):5.0f} Hz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
