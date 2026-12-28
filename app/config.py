"""Shared configuration, defaults and persistent user preferences."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Optional

APP_NAME = "Local Transcriber"

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output"
INPUT_DIR = ROOT / "input"
LOG_DIR = ROOT / "logs"
CONFIG_DIR = ROOT / "config"
# Tests point this at a throw-away file so they never touch real preferences.
SETTINGS_PATH = Path(os.environ.get("TRANSCRIBER_SETTINGS_FILE") or CONFIG_DIR / "settings.json")

MEDIA_EXTENSIONS = {
    ".m4a", ".mp3", ".wav", ".flac", ".ogg", ".opus", ".aac", ".wma", ".aiff", ".aif", ".amr", ".caf",
    ".mp4", ".mov", ".mkv", ".avi", ".webm", ".wmv", ".m4v", ".mpg", ".mpeg", ".3gp", ".ts",
}

# Whisper models offered in the interface (name -> short description).
MODEL_CHOICES = {
    "large-v3": "Most accurate (recommended)",
    "large-v3-turbo": "About twice as fast, half the VRAM, slightly less accurate",
    "distil-large-v3.5": "Fast, English only",
    "large-v2": "Previous generation large model",
    "medium": "Faster, less accurate",
    "medium.en": "Faster, English only",
    "small": "Quick drafts",
    "small.en": "Quick drafts, English only",
    "base": "Very fast, rough",
    "tiny": "Fastest, roughest",
}

COMPUTE_TYPES = ["int8_float16", "float16", "int8", "float32"]
EXPORT_FORMATS = ["txt", "md", "json", "srt"]

# Performance presets. Values measured on an RTX 4060 Laptop GPU (8 GB) - see docs/USER_GUIDE.md.
# large-v3 on a 10-minute file: batch 1 = 32 s / 2.8 GB, batch 4 = 20 s / 4.1 GB, batch 8 = 17 s / 5.8 GB
# (VRAM above the desktop's own ~1.3 GB). Batch 16 and float16 at batch 8 overflow 8 GB and run 3-7x slower.
PRESETS = {
    "Balanced (recommended for 8 GB)": {"device": "cuda", "compute_type": "int8_float16", "batch_size": 4},
    "Fastest (needs ~6 GB free VRAM)": {"device": "cuda", "compute_type": "int8_float16", "batch_size": 8},
    "Low VRAM (GPU shared with other apps)": {"device": "cuda", "compute_type": "int8_float16", "batch_size": 1},
    "Full precision (float16)": {"device": "cuda", "compute_type": "float16", "batch_size": 2},
    "CPU only (slow)": {"device": "cpu", "compute_type": "int8", "batch_size": 4},
}
DEFAULT_PRESET = "Balanced (recommended for 8 GB)"

DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"

# Nudges Whisper toward keeping filler words instead of silently "cleaning up" speech.
# Deliberately short: a longer version of this prompt made large-v3 skip whole phrases (see
# docs/USER_GUIDE.md). Any prompt carries some of that risk, which is why a prompted run is always
# cross-checked against an unprompted pass (JobConfig.verify).
VERBATIM_PROMPT = "Um, uh, like, you know, I mean."


@dataclass
class JobConfig:
    """Everything needed to process one recording."""

    input_path: str = ""
    output_dir: str = ""                      # folder that receives <name>/<name>.txt etc.
    model: str = "large-v3"
    language: Optional[str] = "en"            # None = auto-detect
    device: str = "cuda"
    compute_type: str = "int8_float16"
    batch_size: int = 4
    beam_size: int = 5
    verbatim: bool = False                    # keep filler words where possible
    vocabulary: str = ""                      # optional names / jargon hints
    verify: bool = True                       # cross-check prompted runs with an unprompted pass
    align: bool = True                        # word-level timestamps
    diarize: bool = True
    num_speakers: Optional[int] = None        # exact count; None = auto
    min_speakers: Optional[int] = None
    max_speakers: Optional[int] = None
    diarize_model: str = DIARIZATION_MODEL
    speaker_names: dict = field(default_factory=dict)   # {"SPEAKER_00": "Alex"}
    formats: list = field(default_factory=lambda: list(EXPORT_FORMATS))
    unload_between_stages: bool = True
    make_samples: bool = True
    offline: str = "auto"                     # "auto" | "always" | "never"
    title: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "JobConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


DEFAULT_SETTINGS: dict[str, Any] = {
    "output_dir": str(OUTPUT_DIR),
    "model": "large-v3",
    "language": "en",
    "preset": DEFAULT_PRESET,
    "device": "cuda",
    "compute_type": "int8_float16",
    "batch_size": 4,
    "beam_size": 5,
    "verbatim": False,
    "vocabulary": "",
    "verify": True,
    "diarize": True,
    "speaker_mode": "auto",        # "auto" | "exact" | "range"
    "num_speakers": 2,
    "min_speakers": 1,
    "max_speakers": 6,
    "formats": list(EXPORT_FORMATS),
    "unload_between_stages": True,
    "open_folder_when_done": False,
    "last_input_dir": "",
    "window_geometry": "",
    # Seconds of processing per second of audio, per stage; refined after every run
    # and used for the "time remaining" estimate.
    "stage_rates": {},
}


def load_settings() -> dict:
    settings = json.loads(json.dumps(DEFAULT_SETTINGS))
    try:
        stored = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        if isinstance(stored, dict):
            settings.update(stored)
    except FileNotFoundError:
        pass
    except Exception:
        # A corrupt preferences file must never stop the app from starting.
        pass
    return settings


def save_settings(settings: dict) -> None:
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = SETTINGS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    tmp.replace(SETTINGS_PATH)
