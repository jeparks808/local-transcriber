"""Editable transcription projects.

A project is one `<name>.ltproj` file next to the transcript. It holds the corrected transcript
document and points at the original recording (never modified) and at an untouched copy of the
machine transcription (`<name>.original.json`), so nothing is ever re-processed or lost.

This module has no GUI code: every edit the editor offers is a method here, so it can be tested
without a window.
"""
from __future__ import annotations

import copy
import difflib
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional

PROJECT_SCHEMA = "local-transcriber-project/1"
PROJECT_SUFFIX = ".ltproj"
UNDO_LIMIT = 200
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class ProjectError(Exception):
    pass


def detection_mode(settings: Optional[dict]) -> tuple[Optional[str], str]:
    """How a transcript's speakers were last detected, from its `settings`:
    ("auto" | "exact" | "range" | None, the same in words)."""
    s = settings or {}
    if not s.get("diarized"):
        return None, ""
    if s.get("requested_speakers"):
        n = int(s["requested_speakers"])
        return "exact", f"the count was set to {n}"
    if s.get("min_speakers") or s.get("max_speakers"):
        lo, hi = s.get("min_speakers") or 1, s.get("max_speakers") or "any"
        return "range", f"the count was set to between {lo} and {hi}"
    return "auto", "counted automatically"


def _clean_doc(doc: dict) -> dict:
    for turn in doc.get("turns", []):
        turn.pop("speaker_name", None)       # derived on export
        turn.pop("text_flagged", None)
        turn.setdefault("notes", [])
    doc.setdefault("speakers", {})
    doc.setdefault("speaker_order", list(doc["speakers"]))
    return doc


def doc_from_whisperx(data: dict, source: Optional[Path]) -> dict:
    """Build a transcript document from a plain WhisperX result (`whisperx --output_format json`)."""
    turns: list[dict] = []
    speakers: dict[str, dict] = {}
    for seg in data.get("segments", []):
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        s0, s1 = float(seg.get("start", 0.0)), float(seg.get("end", 0.0))
        raw_words = [w for w in seg.get("words") or [] if (w.get("word") or "").strip()]
        words, last = [], s0
        for w in raw_words:
            start = float(w["start"]) if w.get("start") is not None else last
            end = float(w["end"]) if w.get("end") is not None else start
            item = {"word": w["word"].strip(), "start": round(start, 3), "end": round(end, 3)}
            if w.get("score") is not None:
                item["score"] = round(float(w["score"]), 3)
            if w.get("start") is None:
                item["estimated_time"] = True
            words.append(item)
            last = end
        if not words:       # un-aligned result: spread the words evenly over the segment
            tokens = text.split()
            step = (s1 - s0) / max(len(tokens), 1)
            words = [{"word": t, "start": round(s0 + i * step, 3), "end": round(s0 + (i + 1) * step, 3),
                      "estimated_time": True} for i, t in enumerate(tokens)]
        label = seg.get("speaker") or None
        if label:
            speakers.setdefault(label, {"talk_time_sec": 0.0, "word_count": 0, "first_start": s0})
        if turns and turns[-1]["speaker"] == label and s0 - turns[-1]["end"] < 2.0:
            turns[-1]["words"].extend(words)
            turns[-1]["end"] = round(s1, 3)
        else:
            turns.append({"speaker": label, "start": round(s0, 3), "end": round(s1, 3), "words": words, "notes": []})
    order = list(speakers)
    for i, label in enumerate(order, 1):
        speakers[label].update({"display": f"Speaker {i}", "name": None, "samples": []})
    for t in turns:
        t["text"] = " ".join(w["word"] for w in t["words"])
    duration = turns[-1]["end"] if turns else 0.0
    src = {"filename": source.name if source else "", "path": str(source) if source else "", "duration_sec": duration}
    return {"schema": "local-transcriber/1", "title": source.stem if source else "Imported transcript",
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": src, "language": data.get("language"),
            "settings": {"model": "imported"}, "speakers": speakers, "speaker_order": order, "turns": turns,
            "diarization": [], "stats": {}, "notes": ["Imported from a WhisperX JSON result."], "diarize_error": None}


def retime_words(old: list[dict], tokens: list[str], span: tuple[float, float]) -> list[dict]:
    """Map edited text back onto word timings.

    Words that were not touched keep their exact timing and confidence. Replaced or inserted
    words share out the time between their untouched neighbours and are marked `edited`.
    """
    old_tokens = [w["word"] for w in old]
    matcher = difflib.SequenceMatcher(None, old_tokens, tokens, autojunk=False)
    out: list[dict] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            out.extend(copy.deepcopy(old[i1:i2]))
            continue
        if tag == "delete":
            continue
        new = tokens[j1:j2]
        if tag == "replace" and (i2 - i1) == len(new):
            for w, tok in zip(old[i1:i2], new):       # one-for-one correction keeps the timing
                out.append({"word": tok, "start": w["start"], "end": w["end"], "edited": True})
            continue
        if tag == "replace":
            lo, hi = old[i1]["start"], old[i2 - 1]["end"]
        else:   # pure insertion: use the gap between the neighbours
            lo = old[i1 - 1]["end"] if i1 > 0 else span[0]
            hi = old[i1]["start"] if i1 < len(old) else span[1]
        hi = max(hi, lo)
        step = (hi - lo) / len(new)
        for k, tok in enumerate(new):
            out.append({"word": tok, "start": round(lo + k * step, 3), "end": round(lo + (k + 1) * step, 3),
                        "edited": True, "estimated_time": True})
    return out


class Project:
    def __init__(self, path: Path, doc: dict, audio: Optional[Path], original: Optional[Path]):
        self.path = Path(path)
        self.doc = _clean_doc(doc)
        self.audio = Path(audio) if audio else None
        self.original = Path(original) if original else None
        self._undo: list[tuple[str, str]] = []
        self._redo: list[tuple[str, str]] = []
        self.dirty = False
        self.saved_at: Optional[float] = None

    # ------------------------------------------------------------------ open / save

    @classmethod
    def open(cls, path: Path) -> "Project":
        """Open a .ltproj, one of this app's transcript .json files, or a raw WhisperX .json."""
        path = Path(path)
        if not path.is_file():
            raise ProjectError(f"File not found: {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            raise ProjectError(f"{path.name} is not a readable JSON file: {exc}") from exc
        if data.get("schema") == PROJECT_SCHEMA:
            base = path.parent
            audio = data.get("audio")
            original = data.get("original")
            proj = cls(path, data["doc"], audio, (base / original) if original else None)
            proj.saved_at = path.stat().st_mtime
            return proj
        proj_path = path.with_suffix(PROJECT_SUFFIX)
        if path.suffix.lower() == ".json" and proj_path.exists() and proj_path != path:
            return cls.open(proj_path)        # corrections already exist: never start over
        if str(data.get("schema", "")).startswith("local-transcriber/"):
            doc, audio = data, data.get("source", {}).get("path")
        elif isinstance(data.get("segments"), list):
            audio = None
            for ext in (".m4a", ".mp3", ".wav", ".mp4", ".flac", ".mov", ".mkv", ".ogg", ".aac", ".caf"):
                if path.with_suffix(ext).exists():
                    audio = path.with_suffix(ext)
                    break
            doc = doc_from_whisperx(data, audio)
        else:
            raise ProjectError(f"{path.name} is neither a project, a Local Transcriber transcript nor a WhisperX result.")
        # keep the machine transcription exactly as it was produced
        original = path.with_name(path.stem + ".original.json")
        if not original.exists():
            shutil.copy2(path, original)
        proj = cls(proj_path, doc, audio, original)
        proj.save()
        return proj

    def save(self) -> None:
        payload = {
            "schema": PROJECT_SCHEMA, "saved": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "audio": str(self.audio) if self.audio else None,
            "original": self.original.name if self.original else None,
            "doc": self.doc,
        }
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)
        self.dirty = False
        self.saved_at = time.time()

    def export(self, formats: list[str], out_dir: Optional[Path] = None, stem: Optional[str] = None) -> dict:
        from .exporters import export_all

        self._refresh_counts()
        return export_all(self.doc, Path(out_dir or self.path.parent), stem or self.path.stem, formats)

    # ------------------------------------------------------------------ undo / redo

    def _state(self) -> str:
        d = self.doc
        return json.dumps({"turns": d["turns"], "speakers": d["speakers"], "speaker_order": d["speaker_order"],
                           "diarization": d.get("diarization", [])}, ensure_ascii=False)

    def _restore(self, state: str) -> None:
        data = json.loads(state)
        self.doc["turns"], self.doc["speakers"], self.doc["speaker_order"] = \
            data["turns"], data["speakers"], data["speaker_order"]
        if "diarization" in data:
            self.doc["diarization"] = data["diarization"]

    def checkpoint(self, label: str) -> None:
        """Call before changing anything; makes the change undoable."""
        self._undo.append((label, self._state()))
        del self._undo[:-UNDO_LIMIT]
        self._redo.clear()
        self.dirty = True

    def can_undo(self) -> Optional[str]:
        return self._undo[-1][0] if self._undo else None

    def can_redo(self) -> Optional[str]:
        return self._redo[-1][0] if self._redo else None

    def undo(self) -> Optional[str]:
        if not self._undo:
            return None
        label, state = self._undo.pop()
        self._redo.append((label, self._state()))
        self._restore(state)
        self.dirty = True
        return label

    def redo(self) -> Optional[str]:
        if not self._redo:
            return None
        label, state = self._redo.pop()
        self._undo.append((label, self._state()))
        self._restore(state)
        self.dirty = True
        return label

    # ------------------------------------------------------------------ queries

    @property
    def turns(self) -> list[dict]:
        return self.doc["turns"]

    @property
    def duration(self) -> float:
        d = self.doc.get("source", {}).get("duration_sec") or 0.0
        return float(d or (self.turns[-1]["end"] if self.turns else 0.0))

    def speaker_label(self, label: Optional[str]) -> str:
        from .postprocess import speaker_name

        return speaker_name(self.doc, label)

    def _refresh_counts(self) -> None:
        for s in self.doc["speakers"].values():
            s["word_count"] = 0
        for t in self.turns:
            t["text"] = " ".join(w["word"] for w in t["words"])
            if t["words"]:
                t["start"], t["end"] = t["words"][0]["start"], max(w["end"] for w in t["words"])
            if t.get("speaker") in self.doc["speakers"]:
                self.doc["speakers"][t["speaker"]]["word_count"] += len(t["words"])

    # ------------------------------------------------------------------ text edits

    def set_turn_text(self, index: int, text: str) -> bool:
        """Replace a turn's wording. Returns False when nothing changed."""
        turn = self.turns[index]
        tokens = text.split()
        if tokens == [w["word"] for w in turn["words"]]:
            return False
        self.checkpoint("edit text")
        if not tokens:
            del self.turns[index]
            return True
        old_count = len(turn["words"])
        turn["words"] = retime_words(turn["words"], tokens, (turn["start"], turn["end"]))
        turn["text"] = " ".join(tokens)
        for note in turn.get("notes", []):         # keep notes roughly where they were
            note["at_word"] = min(len(tokens), round(note.get("at_word", 0) * len(tokens) / max(old_count, 1)))
        return True

    def replace_all(self, find: str, replace: str, match_case: bool = False, whole_word: bool = False) -> int:
        import re

        if not find:
            return 0
        pattern = re.escape(find)
        if whole_word:
            pattern = r"(?<!\w)" + pattern + r"(?!\w)"
        rx = re.compile(pattern, 0 if match_case else re.IGNORECASE)
        hits = sum(len(rx.findall(" ".join(w["word"] for w in t["words"]))) for t in self.turns)
        if not hits:
            return 0
        self.checkpoint("replace all")
        keep = []
        for turn in self.turns:
            text = " ".join(w["word"] for w in turn["words"])
            new = rx.sub(lambda _m: replace, text)
            if new != text:
                tokens = new.split()
                turn["words"] = retime_words(turn["words"], tokens, (turn["start"], turn["end"]))
                turn["text"] = " ".join(tokens)
            if turn["words"]:
                keep.append(turn)
        self.doc["turns"] = keep
        return hits

    def split_turn(self, index: int, word_index: int) -> bool:
        turn = self.turns[index]
        if not 0 < word_index < len(turn["words"]):
            return False
        self.checkpoint("split turn")
        first, second = turn["words"][:word_index], turn["words"][word_index:]
        new = {"speaker": turn.get("speaker"), "start": second[0]["start"], "end": max(w["end"] for w in second),
               "text": " ".join(w["word"] for w in second), "words": second,
               "notes": [dict(n, at_word=n.get("at_word", 0) - word_index) for n in turn.get("notes", [])
                         if n.get("at_word", 0) >= word_index]}
        turn["notes"] = [n for n in turn.get("notes", []) if n.get("at_word", 0) < word_index]
        turn["words"], turn["end"] = first, max(w["end"] for w in first)
        turn["text"] = " ".join(w["word"] for w in first)
        self.turns.insert(index + 1, new)
        return True

    def _join(self, index: int) -> None:
        """Fold turn `index` into the one before it."""
        prev, turn = self.turns[index - 1], self.turns[index]
        offset = len(prev["words"])
        prev["words"].extend(turn["words"])
        prev["notes"] = prev.get("notes", []) + [dict(n, at_word=n.get("at_word", 0) + offset)
                                                 for n in turn.get("notes", [])]
        prev["end"] = max(prev["end"], turn["end"])
        prev["text"] = " ".join(w["word"] for w in prev["words"])
        del self.turns[index]

    def merge_with_previous(self, index: int) -> bool:
        if index <= 0:
            return False
        self.checkpoint("merge turns")
        self._join(index)
        return True

    def _join_adjacent(self) -> None:
        i = 1
        while i < len(self.turns):
            a, b = self.turns[i - 1], self.turns[i]
            if a.get("speaker") == b.get("speaker") and a.get("speaker") and b["start"] - a["end"] < 2.0 \
                    and not b.get("overlaps_previous"):
                self._join(i)
            else:
                i += 1

    # ------------------------------------------------------------------ speakers

    def rename_speaker(self, label: str, name: str) -> bool:
        name = name.strip()
        if label not in self.doc["speakers"] or (self.doc["speakers"][label].get("name") or "") == name:
            return False
        self.checkpoint("rename speaker")
        self.doc["speakers"][label]["name"] = name or None
        return True

    def add_speaker(self, name: str = "") -> str:
        self.checkpoint("add speaker")
        n = 0
        while f"SPEAKER_{n:02d}" in self.doc["speakers"]:
            n += 1
        label = f"SPEAKER_{n:02d}"
        self.doc["speakers"][label] = {"talk_time_sec": 0.0, "word_count": 0, "first_start": 0.0,
                                       "display": f"Speaker {len(self.doc['speaker_order']) + 1}",
                                       "name": name.strip() or None, "samples": []}
        self.doc["speaker_order"].append(label)
        return label

    def assign_turn(self, index: int, label: Optional[str]) -> bool:
        turn = self.turns[index]
        if turn.get("speaker") == label:
            return False
        self.checkpoint("reassign speaker")
        turn["speaker"] = label
        turn.pop("overlaps_previous", None)
        return True

    def merge_speakers(self, source: str, target: str) -> bool:
        """Everything `source` said becomes `target`'s; `source` disappears."""
        if source == target or source not in self.doc["speakers"] or target not in self.doc["speakers"]:
            return False
        self.checkpoint("merge speakers")
        for turn in self.turns:
            if turn.get("speaker") == source:
                turn["speaker"] = target
            for note in turn.get("notes", []):
                if note.get("speaker") == source:
                    note["speaker"] = target
        for row in self.doc.get("diarization", []):
            if row.get("speaker") == source:
                row["speaker"] = target
        s, t = self.doc["speakers"].pop(source), self.doc["speakers"][target]
        t["talk_time_sec"] = round(t.get("talk_time_sec", 0) + s.get("talk_time_sec", 0), 1)
        self.doc["speaker_order"] = [x for x in self.doc["speaker_order"] if x != source]
        self._join_adjacent()
        return True

    def apply_diarization(self, rows: list[dict], num_speakers: Optional[int] = None,
                          min_speakers: Optional[int] = None, max_speakers: Optional[int] = None,
                          exclusive: Optional[list[dict]] = None, voice: Optional[dict] = None) -> int:
        """Re-label who said what from a fresh speaker detection, keeping every word (and every
        correction) as it is. Turns, [inaudible]/[crosstalk] notes and overlap tags are rebuilt.
        `exclusive` and `voice` are the detection's one-speaker-at-a-time timeline and voice track
        (see speakers.label_words); words are labelled exactly as in a new transcript.
        A new speaker keeps an old speaker's name when they clearly are the same voice.
        Returns the number of speakers found."""
        from .postprocess import _SENT_END, _add_notes, _split_long_turn, _tag_overlaps, _talk_time
        from .speakers import Intervals, drop_phantom_speakers, label_words

        def clean(rs) -> list[dict]:
            return [{"start": float(r["start"]), "end": float(r["end"]), "speaker": str(r["speaker"])} for r in rs or []]

        rows, exclusive = clean(rows), clean(exclusive)
        if not rows:
            raise ProjectError("Speaker detection found no speech in the recording.")
        self.checkpoint("re-detect speakers")
        items = []
        for t in self.turns:
            for w in t["words"]:
                items.append({"w": w, "text": w["word"], "start": float(w["start"]), "end": float(w["end"]),
                              "old": t.get("speaker"), "block": t.get("word_timestamps") is False, "speaker": None})
        items.sort(key=lambda x: (x["start"], x["end"]))

        # 1. sentences: up to closing punctuation, or a pause of 1.5 s
        sent = 0
        for i, x in enumerate(items):
            if i and x["start"] - items[i - 1]["end"] >= 1.5 and items[i - 1]["sent"] == sent:
                sent += 1
            x["sent"] = sent
            if _SENT_END.search(x["text"]):
                sent += 1

        # 2. who said each word (the same rules as for a new transcript)
        check = label_words(items, rows, exclusive or None, voice)
        rows = drop_phantom_speakers(rows, {x["speaker"] for x in items})
        diar = Intervals(rows)

        # 3. rebuild the turns
        turns: list[dict] = []
        groups: list[tuple[str, list[dict]]] = []
        for x in items:
            if groups and groups[-1][0] == x["speaker"]:
                groups[-1][1].append(x)
            else:
                groups.append((x["speaker"], [x]))
        for speaker, group in groups:
            for i, part in enumerate(_split_long_turn(group)):
                words = [x["w"] for x in part]
                turn = {"speaker": speaker, "start": round(part[0]["start"], 3),
                        "end": round(max(x["end"] for x in part), 3),
                        "text": " ".join(w["word"] for w in words), "words": words, "notes": []}
                if i:
                    turn["continued"] = True
                if any(x["block"] for x in part):
                    turn["word_timestamps"] = False
                turns.append(turn)
        _add_notes(turns, items, rows)
        _tag_overlaps(turns, diar)

        # 4. speakers in order of first appearance; carry names over to the matching new voice
        old_speakers = self.doc.get("speakers", {})
        together: dict[tuple, float] = {}
        for x in items:
            if x["old"] in old_speakers:
                key = (x["old"], x["speaker"])
                together[key] = together.get(key, 0.0) + max(x["end"] - x["start"], 0.02)
        speakers: dict[str, dict] = {}
        for r in rows:
            s = speakers.setdefault(r["speaker"], {"talk_time_sec": 0.0, "word_count": 0, "first_start": r["start"]})
            s["first_start"] = min(s["first_start"], r["start"])
        for t in turns:
            s = speakers.setdefault(t["speaker"], {"talk_time_sec": 0.0, "word_count": 0, "first_start": t["start"]})
            s["first_start"] = min(s["first_start"], t["start"])
        for label, seconds in _talk_time(items, rows).items():
            if label in speakers:
                speakers[label]["talk_time_sec"] = seconds
        spoken = [t["speaker"] for t in turns]
        order = sorted(speakers, key=lambda k: (spoken.index(k) if k in spoken else 10**9, speakers[k]["first_start"]))
        names, used_old = {}, set()
        for (old, new), _sec in sorted(together.items(), key=lambda kv: -kv[1]):
            if old not in used_old and new not in names:
                used_old.add(old)
                names[new] = old_speakers[old].get("name")
        for i, label in enumerate(order, 1):
            s = speakers[label]
            s.update({"talk_time_sec": round(s["talk_time_sec"], 1), "first_start": round(s["first_start"], 2),
                      "display": f"Speaker {i}", "name": names.get(label), "samples": []})
        self.doc["turns"], self.doc["speakers"], self.doc["speaker_order"] = turns, speakers, order
        self.doc["diarization"] = [{k: (round(v, 3) if k != "speaker" else v) for k, v in r.items()} for r in rows]
        self.doc["diarize_error"] = None
        self.doc.setdefault("settings", {}).update({
            "diarized": True, "requested_speakers": num_speakers, "min_speakers": min_speakers,
            "max_speakers": max_speakers})
        self.doc.setdefault("stats", {})["speaker_check"] = check
        self._refresh_counts()
        return len(order)

    # ------------------------------------------------------------------ re-transcription

    def replace_range(self, start: float, end: float, new_words: list[dict]) -> int:
        """Swap the words between `start` and `end` for `new_words` (absolute times). Each new
        word goes to the turn that was speaking at that moment. Returns the number removed."""
        self.checkpoint("re-transcribe selection")
        spans = [(t["start"], t["end"]) for t in self.turns]
        removed = 0
        for turn in self.turns:
            kept = [w for w in turn["words"] if not start <= (w["start"] + w["end"]) / 2 <= end]
            removed += len(turn["words"]) - len(kept)
            turn["words"] = kept
        if spans:
            for w in new_words:
                mid = (w["start"] + w["end"]) / 2
                best = min(range(len(spans)), key=lambda i: 0.0 if spans[i][0] <= mid <= spans[i][1]
                           else min(abs(mid - spans[i][0]), abs(mid - spans[i][1])))
                self.turns[best]["words"].append(dict(w, redone=True))
        for turn in self.turns:
            turn["words"].sort(key=lambda w: (w["start"], w["end"]))
        self.doc["turns"] = [t for t in self.turns if t["words"]]
        self._refresh_counts()
        return removed


# ---------------------------------------------------------------------- audio helpers

def waveform_peaks(audio: Path, cache: Path, rate: int = 200):
    """Min/max envelope of the recording (`rate` points per second) for drawing, cached on disk.
    The recording itself is only read."""
    import numpy as np

    try:
        if cache.exists() and cache.stat().st_mtime >= Path(audio).stat().st_mtime:
            return np.load(cache)
    except Exception:
        pass
    sr = 8000
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(audio), "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
                         capture_output=True, creationflags=_NO_WINDOW).stdout
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    hop = sr // rate
    n = len(samples) // hop
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    frames = samples[: n * hop].reshape(n, hop)
    peaks = np.stack([frames.min(axis=1), frames.max(axis=1)], axis=1).astype(np.float32)
    try:
        np.save(cache, peaks)
    except Exception:
        pass
    return peaks


def cut_clip(audio: Path, start: float, end: float, dest: Path) -> Path:
    """Copy part of the recording into a temporary WAV for re-transcription."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(audio),
                    "-ac", "1", "-ar", "16000", str(dest)], check=True, capture_output=True, creationflags=_NO_WINDOW)
    return dest
