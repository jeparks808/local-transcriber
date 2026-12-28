"""The bundled two-speaker recording and what is known about it, shared by all the tests.

tests/data/README.md says where the recording comes from. Nothing here is taken from the app's own
output: the text is the published play, and the times were measured from pauses and voice pitch in
the waveform (tools/speaker_changes.py).
"""
from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

from app.config import JobConfig
from app.exporters import export_all
from app.postprocess import build_document

DATA = Path(__file__).resolve().parent / "data"
AUDIO = DATA / "public domain interview.m4a"
RAW = DATA / "interview_raw.json"            # saved WhisperX output, so most tests need no GPU
LENGTH = 57.75                               # seconds
# When each of the six turns begins, and when the last one ends (seconds).
BOUNDS = [0.30, 14.10, 32.34, 41.06, 45.02, 50.91, 57.51]
# Oscar Wilde, The Importance of Being Earnest (1895), Act 1. Jack and Lady Bracknell alternate.
TURNS = [
    "I have a country house with some land, of course, attached to it, about fifteen hundred acres, I believe; "
    "but I don't depend on that for my real income. In fact, as far as I can make out, the poachers are the only "
    "people who make anything out of it.",
    "A country house! How many bedrooms? Well, that point can be cleared up afterwards. You have a town house, "
    "I hope? A girl with a simple, unspoiled nature, like Gwendolen, could hardly be expected to reside in the "
    "country.",
    "Well, I own a house in Belgrave Square, but it is let by the year to Lady Bloxham. Of course, I can get it "
    "back whenever I like, at six months' notice.",
    "Lady Bloxham? I don't know her.",
    "Oh, she goes about very little. She is a lady considerably advanced in years.",
    "Ah, nowadays that is no guarantee of respectability of character. What number in Belgrave Square?",
]


def speakers() -> list[dict]:
    """The true speaker timeline, in the form a speaker detector reports it."""
    return [{"start": a, "end": b, "speaker": f"SPEAKER_0{i % 2}"} for i, (a, b) in enumerate(zip(BOUNDS, BOUNDS[1:]))]


def load_raw(diarization: list) -> dict:
    """The saved recognition result, with `diarization` as the detected speakers."""
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    raw["diarization"] = diarization
    raw["source"]["path"] = str(AUDIO)
    return raw


def likeness(heard: str, written: str) -> float:
    """Word-sequence similarity (0 - 1) of two texts, ignoring case and punctuation: the ratio of
    difflib.SequenceMatcher over their words. It is not a word error rate or a share of correct words."""
    a, b = (re.findall(r"[a-z0-9']+", s.lower().replace("\u2019", "'")) for s in (heard, written))
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def write_transcript(folder: Path) -> Path:
    """Write a finished transcript .json into `folder` and return its path."""
    doc = build_document(JobConfig(input_path=str(AUDIO), num_speakers=2), load_raw(speakers()))
    return Path(export_all(doc, Path(folder), AUDIO.stem, ["json"])["json"])
