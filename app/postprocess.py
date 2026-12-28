"""Turn raw WhisperX output into a speaker-labelled transcript document.

Nothing here invents text: words come straight from Whisper, and anything doubtful is
flagged (low-confidence words, speech that was detected but not transcribed, crosstalk).
"""
from __future__ import annotations

import bisect
import re
import time
from pathlib import Path
from typing import Optional

from . import __version__
from .config import VERBATIM_PROMPT, JobConfig
from .speakers import (SENTENCE_DOMINANCE, VOICE_CLEAR, VOICE_OVERRULE, Intervals, drop_phantom_speakers,
                       label_words, spoken_end)

SCHEMA = "local-transcriber/1"

# Tunable thresholds (also recorded in every JSON export).
LOW_WORD_SCORE = 0.20          # wav2vec2 alignment confidence below this => word flagged uncertain
LOW_SHORT_WORD_SCORE = 0.05    # ...but words of 1-3 letters ("I", "a", "of") routinely score low; stricter bar

LOW_SEGMENT_LOGPROB = -1.0     # Whisper average log-probability below this => whole chunk flagged
MIN_NOTE_SEC = 1.0             # shortest untranscribed-speech / crosstalk span worth reporting
LONG_TURN_SEC = 75.0           # monologues longer than this get timestamped paragraph breaks
OVERLAP_SEC = 0.30             # minimum simultaneous speech to tag a turn as overlapping
OVERLAP_WINDOW_SEC = 1.5       # how far either side of a speaker change to look for it

_SENT_END = re.compile(r"[.!?…][\"')\]]*$")


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", text.lower()).strip()


_PROMPT_NORM = _norm(VERBATIM_PROMPT)


def _looks_like_prompt_echo(text: str) -> bool:
    """Whisper occasionally parrots its prompt over silence; never let that into a transcript."""
    n = _norm(text)
    if len(n) < 20:
        return False
    # The segment must be (nearly) nothing but the prompt; real speech that merely contains
    # the same filler words is kept.
    return n in _PROMPT_NORM or (_PROMPT_NORM in n and len(n) <= len(_PROMPT_NORM) + 12)


_Intervals = Intervals          # older name, still imported elsewhere


def _flatten_words(segments: list[dict], notes: list[str]) -> list[dict]:
    words: list[dict] = []
    dropped = 0
    for si, seg in enumerate(segments):
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        if _looks_like_prompt_echo(text):
            dropped += 1
            continue
        logprob = seg.get("avg_logprob")
        seg_words = seg.get("words") or []
        if not seg_words:
            words.append({
                "text": text, "start": float(seg["start"]), "end": float(seg["end"]), "score": None,
                "speaker": seg.get("speaker"), "seg": si, "timed": True, "block": True, "logprob": logprob,
            })
            continue
        seg_start, seg_end = float(seg["start"]), float(seg["end"])
        chunk: list[dict] = []
        for w in seg_words:
            token = (w.get("word") or "").strip()
            if not token:
                continue
            chunk.append({
                "text": token,
                "start": float(w["start"]) if w.get("start") is not None else None,
                "end": float(w["end"]) if w.get("end") is not None else None,
                "score": float(w["score"]) if w.get("score") is not None else None,
                "speaker": w.get("speaker"), "seg": si, "timed": w.get("start") is not None,
                "block": False, "logprob": logprob,
            })
        # Words the aligner could not place (digits, symbols) borrow their neighbours' times.
        for i, w in enumerate(chunk):
            if w["start"] is None:
                prev_end = next((c["end"] for c in reversed(chunk[:i]) if c["end"] is not None), seg_start)
                next_start = next((c["start"] for c in chunk[i + 1:] if c["start"] is not None), seg_end)
                w["start"] = prev_end
                w["end"] = max(prev_end, next_start)
            elif w["end"] is None:
                w["end"] = w["start"]
        words.extend(chunk)
    if dropped:
        notes.append(f"Removed {dropped} segment(s) where the model echoed its own prompt instead of audio.")
    words.sort(key=lambda w: (w["start"], w["end"]))
    return words


def _assign_speakers(words: list[dict], raw: dict) -> dict:
    """Label every word (see speakers.label_words). Whisper's sentences are the sentences."""
    for w in words:
        w["sent"] = w["seg"]
    return label_words(words, raw.get("diarization", []), raw.get("diarization_exclusive") or None,
                       raw.get("voice"))


def speaker_check_text(check: Optional[dict]) -> Optional[str]:
    """What the voice comparison changed, in plain words - or None when it was nothing notable."""
    check = check or {}
    missed, fixed = check.get("voice_labelled_words", 0), check.get("voice_corrected_words", 0)
    parts = []
    if missed >= 20:
        parts.append(f"{missed:,} words the speaker detector did not hear were assigned by voice")
    if fixed >= 20:
        parts.append(f"{fixed:,} words were moved to the speaker whose voice they match")
    return "; ".join(parts) if parts else None


def _talk_time(words: list[dict], diar_rows: list[dict]) -> dict:
    """Seconds each speaker talks: what the diarizer heard, plus their words it did not hear."""
    heard = Intervals(diar_rows)
    out: dict[str, float] = {}
    for row in diar_rows:
        out[row["speaker"]] = out.get(row["speaker"], 0.0) + row["end"] - row["start"]
    for w in words:
        if w["speaker"] and not heard.overlapping(w["start"], max(w["end"], w["start"] + 0.02)):
            out[w["speaker"]] = out.get(w["speaker"], 0.0) + max(spoken_end(w) - w["start"], 0.02)
    return out


def _split_long_turn(words: list[dict]) -> list[list[dict]]:
    """Break a long monologue into paragraphs at sentence boundaries."""
    if not words or words[-1]["end"] - words[0]["start"] <= LONG_TURN_SEC:
        return [words]
    parts, cur = [], []
    for w in words:
        cur.append(w)
        if _SENT_END.search(w["text"]) and w["end"] - cur[0]["start"] >= LONG_TURN_SEC * 0.6:
            parts.append(cur)
            cur = []
    if cur:
        if parts and cur[-1]["end"] - cur[0]["start"] < 8:
            parts[-1].extend(cur)
        else:
            parts.append(cur)
    return parts


def low_alignment(word: str, score) -> bool:
    """True when the aligner could not place this word. Very short words get a stricter bar,
    because they are too brief for the aligner to score well even when they are right."""
    if score is None:
        return False
    letters = sum(ch.isalnum() for ch in word)
    return score < (LOW_SHORT_WORD_SCORE if letters <= 3 else LOW_WORD_SCORE)


def _make_turn(words: list[dict], speaker: Optional[str], continued: bool) -> dict:
    out_words = []
    for w in words:
        uncertain = bool(
            low_alignment(w["text"], w["score"])
            or (w["logprob"] is not None and w["logprob"] < LOW_SEGMENT_LOGPROB)
        )
        item = {"word": w["text"], "start": round(w["start"], 3), "end": round(w["end"], 3)}
        if w["score"] is not None:
            item["score"] = round(w["score"], 3)       # alignment confidence (wav2vec2)
        if w["logprob"] is not None:
            item["logprob"] = round(w["logprob"], 3)   # recognition confidence (Whisper, per chunk)
        if not w["timed"]:
            item["estimated_time"] = True
        if uncertain:
            item["uncertain"] = True
        out_words.append(item)
    turn = {
        "speaker": speaker,
        "start": round(words[0]["start"], 3),
        "end": round(max(w["end"] for w in words), 3),
        "text": " ".join(w["text"] for w in words),
        "words": out_words,
        "notes": [],
    }
    if continued:
        turn["continued"] = True
    if any(w.get("block") for w in words):
        turn["word_timestamps"] = False
    return turn


def _build_turns(words: list[dict], have_speakers: bool) -> list[dict]:
    turns: list[dict] = []
    if not words:
        return turns
    groups: list[tuple[Optional[str], list[dict]]] = []
    if have_speakers:
        for w in words:
            if groups and groups[-1][0] == w["speaker"]:
                groups[-1][1].append(w)
            else:
                groups.append((w["speaker"], [w]))
    else:
        # No speaker labels: paragraph on pauses of 1.5 s or more.
        cur = [words[0]]
        for prev, w in zip(words, words[1:]):
            if w["start"] - prev["end"] >= 1.5 and _SENT_END.search(prev["text"]):
                groups.append((None, cur))
                cur = []
            cur.append(w)
        groups.append((None, cur))
    for speaker, group in groups:
        for i, part in enumerate(_split_long_turn(group)):
            turns.append(_make_turn(part, speaker, continued=i > 0))
    return turns


def _add_notes(turns: list[dict], words: list[dict], diar_rows: list[dict]) -> int:
    """Attach [inaudible] / [crosstalk] markers where the diarizer heard speech with no words."""
    if not turns or not diar_rows:
        return 0
    starts = [w["start"] for w in words]
    count = 0
    turn_starts = [t["start"] for t in turns]
    for row in diar_rows:
        length = row["end"] - row["start"]
        if length < MIN_NOTE_SEC:
            continue
        lo = bisect.bisect_left(starts, row["start"] - 0.25)
        hi = bisect.bisect_right(starts, row["end"] + 0.25)
        inside = [w for w in words[lo:hi] if row["start"] - 0.25 <= (w["start"] + w["end"]) / 2 <= row["end"] + 0.25]
        if any(w["speaker"] == row["speaker"] for w in inside):
            continue
        # how much of this interval is silent with respect to transcribed words?
        kind = "crosstalk" if inside else "inaudible"
        ti = max(bisect.bisect_right(turn_starts, row["start"]) - 1, 0)
        turn = turns[ti]
        at_word = sum(1 for w in turn["words"] if w["start"] < row["start"])
        turn["notes"].append({
            "kind": kind, "speaker": row["speaker"], "start": round(row["start"], 3),
            "end": round(row["end"], 3), "at_word": at_word,
        })
        count += 1
    return count


def _tag_overlaps(turns: list[dict], diar: _Intervals) -> None:
    """Tag a turn when both speakers were talking at once around the hand-over.

    Overlapped words are credited to whoever started first, so the change of speaker in the
    text can sit a little after the real interruption; hence the window on both sides.
    """
    for prev, turn in zip(turns, turns[1:]):
        if not turn["speaker"] or not prev["speaker"] or turn["speaker"] == prev["speaker"]:
            continue
        lo, hi = turn["start"] - OVERLAP_WINDOW_SEC, turn["start"] + OVERLAP_WINDOW_SEC
        rows = diar.overlapping(lo, hi)
        mine = [(max(r["start"], lo), min(r["end"], hi)) for r in rows if r["speaker"] == turn["speaker"]]
        theirs = [(max(r["start"], lo), min(r["end"], hi)) for r in rows if r["speaker"] == prev["speaker"]]
        shared = sum(max(0.0, min(a1, b1) - max(a0, b0)) for a0, a1 in mine for b0, b1 in theirs)
        if shared >= OVERLAP_SEC:
            turn["overlaps_previous"] = True
            turn["overlap_sec"] = round(shared, 2)


def build_document(cfg: JobConfig, raw: dict) -> dict:
    """Assemble the canonical transcript document (the JSON export is exactly this)."""
    notes: list[str] = list(raw.get("warnings", []))
    segments = raw.get("segments", [])
    diar_rows = raw.get("diarization", [])
    diar = _Intervals(diar_rows)
    have_speakers = bool(diar_rows)

    words = _flatten_words(segments, notes)
    check: dict = {}
    if have_speakers and words:
        check = _assign_speakers(words, raw)
        diar_rows = drop_phantom_speakers(diar_rows, {w["speaker"] for w in words})
        diar = Intervals(diar_rows)
        note = speaker_check_text(check)
        if note:
            notes.append("Speaker check: " + note + ".")
    else:
        for w in words:
            w["speaker"] = None
    turns = _build_turns(words, have_speakers)
    note_count = _add_notes(turns, words, diar_rows) if have_speakers else 0
    if have_speakers:
        _tag_overlaps(turns, diar)

    # ---- speakers, ordered by first appearance
    speakers: dict[str, dict] = {}
    for row in diar_rows:
        s = speakers.setdefault(row["speaker"], {"talk_time_sec": 0.0, "word_count": 0, "first_start": row["start"]})
        s["first_start"] = min(s["first_start"], row["start"])
    for t in turns:
        if t["speaker"]:
            s = speakers.setdefault(t["speaker"], {"talk_time_sec": 0.0, "word_count": 0, "first_start": t["start"]})
            s["word_count"] += len(t["words"])
            s["first_start"] = min(s["first_start"], t["start"])
    for label, seconds in (_talk_time(words, diar_rows) if have_speakers else {}).items():
        if label in speakers:
            speakers[label]["talk_time_sec"] = seconds
    spoken = [t["speaker"] for t in turns if t["speaker"]]
    order = sorted(speakers, key=lambda k: (spoken.index(k) if k in spoken else 10**9, speakers[k]["first_start"]))
    names = cfg.speaker_names or {}
    for i, label in enumerate(order, 1):
        s = speakers[label]
        s["talk_time_sec"] = round(s["talk_time_sec"], 1)
        s["first_start"] = round(s["first_start"], 2)
        s["display"] = f"Speaker {i}"
        s["name"] = (names.get(label) or "").strip() or None
        s["samples"] = []

    all_words = [w for t in turns for w in t["words"]]
    uncertain = sum(1 for w in all_words if w.get("uncertain"))
    scores = [w["score"] for w in all_words if "score" in w]
    src = raw["source"]
    title = cfg.title or Path(src["filename"]).stem
    stats = dict(raw.get("stats", {}))
    stats["word_count"] = len(all_words)
    stats["uncertain_word_count"] = uncertain
    stats["mean_word_confidence"] = round(sum(scores) / len(scores), 3) if scores else None
    stats["flagged_spans"] = note_count
    stats["turn_count"] = len(turns)
    if check:
        stats["speaker_check"] = check

    return {
        "schema": SCHEMA,
        "app_version": __version__,
        "title": title,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source": src,
        "language": raw.get("language"),
        "settings": {
            "model": cfg.model, "language": cfg.language, "beam_size": cfg.beam_size, "verbatim": cfg.verbatim,
            "vocabulary": cfg.vocabulary, "completeness_check": bool(stats.get("verification")),
            "aligned": bool(cfg.align), "diarized": have_speakers,
            "diarization_model": cfg.diarize_model if have_speakers else None,
            "requested_speakers": cfg.num_speakers, "min_speakers": cfg.min_speakers,
            "max_speakers": cfg.max_speakers, **stats.get("effective_settings", {}),
        },
        "thresholds": {
            "low_word_score": LOW_WORD_SCORE, "low_short_word_score": LOW_SHORT_WORD_SCORE, "low_segment_logprob": LOW_SEGMENT_LOGPROB,
            "min_note_sec": MIN_NOTE_SEC, "sentence_dominance": SENTENCE_DOMINANCE,
            "voice_clear": VOICE_CLEAR, "voice_overrule": VOICE_OVERRULE,
        },
        "speakers": speakers,
        "speaker_order": order,
        "turns": turns,
        "diarization": diar_rows,
        "stats": stats,
        "notes": notes,
        "diarize_error": raw.get("diarize_error"),
    }


def speaker_name(doc: dict, label: Optional[str]) -> str:
    if not label:
        return ""
    info = doc.get("speakers", {}).get(label)
    if not info:
        return label
    return info.get("name") or info.get("display") or label


def apply_names(doc: dict, names: dict) -> dict:
    """Set display names: {"SPEAKER_00": "Alex", ...}. Empty values clear a name."""
    for label, name in names.items():
        if label in doc.get("speakers", {}):
            doc["speakers"][label]["name"] = (name or "").strip() or None
    return doc
