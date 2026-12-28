"""Cut short per-speaker audio clips so a person can confirm who is who."""
from __future__ import annotations

import html
import logging
import subprocess
from pathlib import Path

from .exporters import ts
from .postprocess import speaker_name

log = logging.getLogger("transcriber.samples")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

CLIPS_PER_SPEAKER = 3
MAX_CLIP_SEC = 12.0
MIN_GOOD_SEC = 3.5


def _pick_turns(doc: dict, label: str) -> list[dict]:
    """Longest clean turns, spread across the recording (start / middle / end)."""
    mine = [t for t in doc["turns"] if t.get("speaker") == label and t["end"] - t["start"] >= 1.0]
    if not mine:
        return []

    def quality(t: dict) -> float:
        length = min(t["end"] - t["start"], MAX_CLIP_SEC)
        penalty = 3.0 * len(t.get("notes", [])) + (2.0 if t.get("overlaps_previous") else 0.0)
        return length - penalty

    total = doc["source"].get("duration_sec") or mine[-1]["end"]
    picks: list[dict] = []
    for i in range(CLIPS_PER_SPEAKER):
        lo, hi = total * i / CLIPS_PER_SPEAKER, total * (i + 1) / CLIPS_PER_SPEAKER
        zone = [t for t in mine if lo <= t["start"] < hi and t not in picks]
        if zone:
            picks.append(max(zone, key=quality))
    for t in sorted(mine, key=quality, reverse=True):       # top up if a zone was empty
        if len(picks) >= CLIPS_PER_SPEAKER:
            break
        if t not in picks:
            picks.append(t)
    good = [t for t in picks if t["end"] - t["start"] >= MIN_GOOD_SEC]
    return sorted(good or picks, key=lambda t: t["start"])


def make_speaker_samples(doc: dict, source: Path, out_dir: Path) -> int:
    """Writes WAV clips to out_dir/speaker_samples and records them in the document."""
    sample_dir = out_dir / "speaker_samples"
    made = 0
    for label in doc.get("speaker_order", []):
        info = doc["speakers"][label]
        info["samples"] = []
        for n, turn in enumerate(_pick_turns(doc, label), 1):
            start = max(turn["start"] - 0.15, 0.0)
            length = min(turn["end"] - turn["start"] + 0.3, MAX_CLIP_SEC)
            sample_dir.mkdir(parents=True, exist_ok=True)
            target = sample_dir / f"{label}_sample{n}.wav"
            cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                   "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(source),
                   "-vn", "-ac", "1", "-ar", "22050", "-c:a", "pcm_s16le", str(target)]
            try:
                subprocess.run(cmd, check=True, capture_output=True, timeout=120, creationflags=_NO_WINDOW)
            except Exception as exc:
                log.warning("could not cut sample %s: %s", target.name, exc)
                continue
            spoken = [w["word"] for w in turn["words"] if w["start"] < start + length]
            info["samples"].append({
                "file": f"speaker_samples/{target.name}", "start": round(start, 2),
                "length": round(length, 2), "text": " ".join(spoken),
            })
            made += 1
    return made


def write_speaker_check_page(doc: dict, out_dir: Path) -> Path:
    """A small self-contained page for listening to each speaker's clips in any browser."""
    cards = []
    for label in doc.get("speaker_order", []):
        info = doc["speakers"][label]
        clips = "".join(
            f"<div class='clip'><audio controls preload='none' src='{html.escape(s['file'])}'></audio>"
            f"<p><span>{ts(s['start'])}</span> {html.escape(s['text'])}</p></div>"
            for s in info.get("samples", [])
        ) or "<p>No clips available.</p>"
        cards.append(
            f"<section><h2>{html.escape(speaker_name(doc, label))} <small>{html.escape(label)} &middot; "
            f"{info.get('talk_time_sec', 0):.0f}s of speech &middot; {info.get('word_count', 0)} words</small></h2>{clips}</section>"
        )
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>Who is who? - {html.escape(doc['title'])}</title>
<style>
body{{font:16px/1.5 'Segoe UI',system-ui,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;color:#1c1d21;background:#f6f6f4}}
h1{{font-size:1.4rem}} section{{background:#fff;border:1px solid #dcdcd6;border-radius:10px;padding:1rem 1.25rem;margin:1rem 0}}
h2{{font-size:1.15rem;margin:.2rem 0 .8rem}} small{{font-weight:400;color:#6b6b66;font-size:.8rem;margin-left:.5rem}}
.clip{{margin:.6rem 0 1rem}} audio{{width:100%}} p{{margin:.3rem 0 0;color:#3a3a36}} span{{color:#6b6b66;font-variant-numeric:tabular-nums;margin-right:.4rem}}
</style></head><body>
<h1>Who is who? &mdash; {html.escape(doc['title'])}</h1>
<p>Play a clip or two for each speaker, then tell the app (or Claude) which name belongs to which speaker.
These clips were cut locally from your recording; nothing was uploaded.</p>
{''.join(cards)}
</body></html>"""
    path = out_dir / "speaker_check.html"
    path.write_text(page, encoding="utf-8")
    return path
