"""Installation self-check ("doctor"). Never prints credentials - only whether one exists."""
from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version

from . import engine
from .config import DIARIZATION_MODEL, ROOT

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _pkg(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "NOT INSTALLED"


def run_diagnostics() -> dict:
    lines: list[str] = []
    problems: list[str] = []

    def add(label: str, value: str, ok: bool = True) -> None:
        lines.append(f"[{'ok' if ok else '!!'}] {label}: {value}")
        if not ok:
            problems.append(f"{label}: {value}")

    add("Windows", platform.platform())
    add("Python", f"{sys.version.split()[0]} ({sys.executable})", sys.version_info[:2] in ((3, 10), (3, 11), (3, 12), (3, 13)))
    add("Install folder", str(ROOT))

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        out = subprocess.run([ffmpeg, "-version"], capture_output=True, text=True, creationflags=_NO_WINDOW).stdout
        add("FFmpeg", (out.splitlines() or ["?"])[0].replace("ffmpeg version ", "")[:60] + f" ({ffmpeg})")
    else:
        add("FFmpeg", "not found on PATH - audio cannot be decoded", False)

    smi = shutil.which("nvidia-smi")
    if smi:
        out = subprocess.run([smi, "--query-gpu=name,driver_version,memory.total,memory.used",
                              "--format=csv,noheader"], capture_output=True, text=True,
                             creationflags=_NO_WINDOW).stdout.strip()
        add("GPU / driver", out or "no GPU reported", bool(out))
    else:
        add("GPU / driver", "nvidia-smi not found (no NVIDIA driver?)", False)

    for name in ("whisperx", "faster-whisper", "ctranslate2", "pyannote-audio", "torch", "torchaudio",
                 "transformers", "huggingface_hub", "numpy", "PySide6-Essentials"):
        v = _pkg(name)
        add(name, v, v != "NOT INSTALLED" or name == "PySide6-Essentials")

    engine.prepare_environment(offline=False)
    try:
        import torch

        cuda = torch.cuda.is_available()
        add("PyTorch CUDA", f"available={cuda}, build cuda={torch.version.cuda}, "
                            f"cuDNN={torch.backends.cudnn.version() if cuda else None}", cuda)
        if cuda:
            x = torch.randn(1024, 1024, device="cuda")
            float((x @ x).sum())
            add("PyTorch GPU test", f"matrix multiply on {torch.cuda.get_device_name(0)} succeeded")
    except Exception as exc:
        add("PyTorch", f"failed to load: {exc}", False)
    try:
        import ctranslate2

        n = ctranslate2.get_cuda_device_count()
        types = sorted(ctranslate2.get_supported_compute_types("cuda")) if n else []
        add("CTranslate2 CUDA", f"devices={n}, int8_float16 supported={'int8_float16' in types}", n > 0)
    except Exception as exc:
        add("CTranslate2", f"failed to load: {exc}", False)

    add("Whisper large-v3 cached", str(engine.repo_cached(engine.WHISPER_REPOS["large-v3"])))
    diar = engine.repo_cached(DIARIZATION_MODEL)
    token = engine.hf_token_present()
    add("Diarization model cached", str(diar))
    add("Hugging Face token stored", "yes" if token else "no", token or diar)
    if not diar and not token:
        problems.append("Speaker labels need a Hugging Face token (Tools > Hugging Face sign-in).")

    text = "\n".join(lines)
    if problems:
        text += "\n\nProblems:\n" + "\n".join(f"  - {p}" for p in problems)
    else:
        text += "\n\nEverything looks good."
    return {"ok": not problems, "text": text, "problems": problems}
