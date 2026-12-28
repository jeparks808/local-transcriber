"""Write a transcript document as TXT, Markdown, JSON and SRT."""
from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path

from .postprocess import speaker_name, speaker_check_text

_SENT_END = re.compile(r"[.!?…][\"')\]]*$")

LEGEND = [
    "[?word?]  low-confidence word(s) - check against the audio",
    "[inaudible Ns]  that speaker was heard but nothing could be transcribed",
    "[crosstalk - Name Ns]  Name spoke over the current speaker; those words were not transcribed",
    "(overlapping)  this turn began while the previous speaker was still talking",
]


def ts(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def srt_ts(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    return f"{ms // 3600000:02d}:{ms % 3600000 // 60000:02d}:{ms % 60000 // 1000:02d},{ms % 1000:03d}"


def duration_text(seconds: float) -> str:
    seconds = int(round(seconds or 0))
    h, m, s = seconds // 3600, seconds % 3600 // 60, seconds % 60
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


def turn_text(doc: dict, turn: dict, flags: bool = True) -> str:
    """Render a turn's words, wrapping uncertain runs and inserting inline notes."""
    words = turn.get("words", [])
    notes_at: dict[int, list[dict]] = {}
    if flags:
        for note in turn.get("notes", []):
            notes_at.setdefault(min(note.get("at_word", len(words)), len(words)), []).append(note)

    def note_text(note: dict) -> str:
        length = max(note["end"] - note["start"], 0)
        if note["kind"] == "crosstalk":
            return f"[crosstalk - {speaker_name(doc, note['speaker'])} {length:.0f}s]"
        if note["speaker"] and note["speaker"] != turn.get("speaker"):
            return f"[inaudible - {speaker_name(doc, note['speaker'])} {length:.0f}s]"
        return f"[inaudible {length:.0f}s]"

    parts: list[str] = []
    run: list[str] = []

    def flush_run() -> None:
        if run:
            parts.append("[?" + " ".join(run) + "?]")
            run.clear()

    for i, w in enumerate(words):
        if i in notes_at:
            flush_run()
            parts.extend(note_text(n) for n in notes_at[i])
        if flags and w.get("uncertain"):
            run.append(w["word"])
        else:
            flush_run()
            parts.append(w["word"])
    flush_run()
    if len(words) in notes_at:
        parts.extend(note_text(n) for n in notes_at[len(words)])
    return " ".join(parts)


def _header_facts(doc: dict) -> list[tuple[str, str]]:
    src, stats, settings = doc["source"], doc.get("stats", {}), doc.get("settings", {})
    people = ", ".join(speaker_name(doc, s) for s in doc.get("speaker_order", [])) or "not identified"
    facts = [
        ("Source file", src.get("filename", "")),
        ("Duration", duration_text(src.get("duration_sec") or 0)),
        ("Speakers", people),
        ("Transcribed", f"{doc.get('created', '').replace('T', ' ')} - Whisper {settings.get('model')} "
                        f"(local, {settings.get('device', 'cpu')})"),
        ("Words", f"{stats.get('word_count', 0):,} ({stats.get('uncertain_word_count', 0)} flagged low-confidence, "
                  f"{stats.get('flagged_spans', 0)} untranscribed/crosstalk spans)"),
    ]
    check = stats.get("verification")
    if check:
        if check.get("chunks_repaired"):
            where = ", ".join(ts(r["start"]) for r in check.get("repairs", [])[:12])
            more = len(check.get("repairs", [])) - 12
            text = (f"two passes compared - {check.get('words_restored', 0)} word(s) the first pass skipped were "
                    f"restored in the 30-second sections starting at {where}" + (f" and {more} more" if more > 0 else ""))
        else:
            text = "two passes compared - nothing was skipped"
        if check.get("low_agreement"):
            text += ("; the passes disagreed (unclear audio - check by ear) in the sections starting at "
                     + ", ".join(ts(r["start"]) for r in check["low_agreement"][:12]))
        facts.append(("Completeness check", text))
    voices = speaker_check_text(stats.get("speaker_check"))
    if voices:
        facts.append(("Speaker check", voices))
    return facts


def _wrap_turn(text: str) -> str:
    """Wrap a turn to 100 columns, but never inside a marker: "[crosstalk - Sam 2s]" can be searched for."""
    text = re.sub(r"\[(?:crosstalk|inaudible)[^\]]*\]", lambda m: m.group().replace(" ", "\0"), text)
    return textwrap.fill(text, width=100, subsequent_indent="    ", break_long_words=False,
                         break_on_hyphens=False).replace("\0", " ")


def to_txt(doc: dict) -> str:
    lines = [doc["title"], "=" * len(doc["title"])]
    lines += [f"{k}: {v}" for k, v in _header_facts(doc)]
    lines += ["", "Legend:"] + [f"  {item}" for item in LEGEND]
    if doc.get("diarize_error"):
        lines += ["", "NOTE: speaker labels are missing - diarization did not run. See the log for details."]
    lines += ["", "-" * 72, ""]
    for turn in doc["turns"]:
        name = speaker_name(doc, turn.get("speaker"))
        tag = " (overlapping)" if turn.get("overlaps_previous") else ""
        head = f"[{ts(turn['start'])}] {name}{tag}:" if name else f"[{ts(turn['start'])}]"
        body = turn_text(doc, turn)
        lines.append(_wrap_turn(f"{head} {body}"))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _md_escape(text: str) -> str:
    return re.sub(r"([\\`*_<>|#])", r"\\\1", text)


def to_markdown(doc: dict) -> str:
    lines = [f"# {_md_escape(doc['title'])}", ""]
    lines += [f"- **{k}:** {_md_escape(v)}" for k, v in _header_facts(doc)]
    lines += ["", "**Legend**", ""] + [f"- `{item.split('  ')[0]}` {item.split('  ', 1)[1]}" for item in LEGEND]
    if doc.get("diarize_error"):
        lines += ["", "> **Note:** speaker labels are missing - diarization did not run."]
    lines += ["", "---", ""]
    for turn in doc["turns"]:
        name = speaker_name(doc, turn.get("speaker"))
        tag = " _(overlapping)_" if turn.get("overlaps_previous") else ""
        head = f"**{_md_escape(name)}** `[{ts(turn['start'])}]`{tag}" if name else f"`[{ts(turn['start'])}]`"
        lines += [head + "  ", _md_escape(turn_text(doc, turn)), ""]
    return "\n".join(lines).rstrip() + "\n"


def to_json(doc: dict) -> str:
    """Full document with word-level timestamps; speaker names resolved alongside the raw labels."""
    out = dict(doc)
    out["turns"] = []
    for turn in doc["turns"]:
        t = dict(turn)
        t["speaker_name"] = speaker_name(doc, turn.get("speaker")) or None
        t["text_flagged"] = turn_text(doc, turn)
        out["turns"].append(t)
    return json.dumps(out, indent=2, ensure_ascii=False)


SRT_MAX_CHARS = 84      # two lines of 42
SRT_MAX_SEC = 7.0
_CLAUSE_END = re.compile(r"[,;:—-][\"')\]]*$")


def _chars(words: list[dict]) -> int:
    return sum(len(w["word"]) for w in words) + max(len(words) - 1, 0)


def _balanced_split(words: list[dict]) -> list[list[dict]]:
    """Split an over-long run of words into similar-sized cues, preferring clause boundaries."""
    if len(words) < 2 or (_chars(words) <= SRT_MAX_CHARS and words[-1]["end"] - words[0]["start"] <= SRT_MAX_SEC):
        return [words]
    target = _chars(words) / 2
    best_i, best_cost, running = 1, float("inf"), 0
    for i in range(1, len(words)):
        running += len(words[i - 1]["word"]) + (1 if i > 1 else 0)
        cost = abs(running - target)
        if _CLAUSE_END.search(words[i - 1]["word"]):
            cost -= target * 0.35
        if cost < best_cost:
            best_i, best_cost = i, cost
    return _balanced_split(words[:best_i]) + _balanced_split(words[best_i:])


def _cues(doc: dict) -> list[dict]:
    cues: list[dict] = []
    for turn in doc["turns"]:
        name = speaker_name(doc, turn.get("speaker"))
        words = turn.get("words", [])
        if turn.get("word_timestamps") is False:
            # No word timings: spread the text across the turn's duration.
            chunks = textwrap.wrap(turn["text"], width=80) or [turn["text"]]
            total = sum(len(c) for c in chunks) or 1
            t = turn["start"]
            for chunk in chunks:
                length = (turn["end"] - turn["start"]) * len(chunk) / total
                cues.append({"start": t, "end": t + length, "text": chunk, "speaker": name})
                t += length
            continue
        # 1. sentences (also break on long pauses)
        sentences: list[list[dict]] = []
        cur: list[dict] = []
        for w in words:
            if cur and w["start"] - cur[-1]["end"] > 1.5:
                sentences.append(cur)
                cur = []
            cur.append(w)
            if _SENT_END.search(w["word"]):
                sentences.append(cur)
                cur = []
        if cur:
            sentences.append(cur)
        # 2. long sentences are halved at the most natural point; 3. tiny neighbours are merged
        pieces: list[list[dict]] = []
        for sentence in sentences:
            pieces.extend(_balanced_split(sentence))
        merged: list[list[dict]] = []
        for piece in pieces:
            if merged:
                prev = merged[-1]
                if (_chars(prev) + 1 + _chars(piece) <= 60 and piece[-1]["end"] - prev[0]["start"] <= 6.0
                        and piece[0]["start"] - prev[-1]["end"] <= 0.8):
                    prev.extend(piece)
                    continue
            merged.append(list(piece))
        for piece in merged:
            cues.append({"start": piece[0]["start"], "end": max(w["end"] for w in piece),
                         "text": " ".join(w["word"] for w in piece), "speaker": name})
    cues.sort(key=lambda c: c["start"])
    for cue, nxt in zip(cues, cues[1:]):
        cue["end"] = max(cue["end"], cue["start"] + 0.6)
        if cue["end"] > nxt["start"] > cue["start"]:
            cue["end"] = nxt["start"]
    if cues:
        cues[-1]["end"] = max(cues[-1]["end"], cues[-1]["start"] + 0.6)
    return cues


def to_srt(doc: dict) -> str:
    blocks = []
    for i, cue in enumerate(_cues(doc), 1):
        text = f"{cue['speaker']}: {cue['text']}" if cue["speaker"] else cue["text"]
        wrapped = "\n".join(textwrap.wrap(text, width=45, break_long_words=False, break_on_hyphens=False))
        blocks.append(f"{i}\n{srt_ts(cue['start'])} --> {srt_ts(cue['end'])}\n{wrapped}\n")
    return "\n".join(blocks)


_WRITERS = {"txt": to_txt, "md": to_markdown, "json": to_json, "srt": to_srt}


def safe_stem(name: str) -> str:
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    return stem or "transcript"


SPEAKER_COLOURS = ["2F6FED", "C2410C", "1D9A6C", "9333EA", "B45309", "0E7490", "BE185D", "4D7C0F"]


def to_docx(doc: dict) -> bytes:
    """A Word document written directly as Office Open XML (no extra library needed)."""
    import io
    import zipfile
    from xml.sax.saxutils import escape

    def run(text: str, bold=False, colour=None, size=None, highlight=None, italic=False) -> str:
        props = ("<w:b/>" if bold else "") + ("<w:i/>" if italic else "")
        if colour:
            props += f'<w:color w:val="{colour}"/>'
        if size:
            props += f'<w:sz w:val="{size}"/>'
        if highlight:
            props += f'<w:highlight w:val="{highlight}"/>'
        return f'<w:r><w:rPr>{props}</w:rPr><w:t xml:space="preserve">{escape(text)}</w:t></w:r>'

    def para(runs: str, after: int = 120) -> str:
        return f'<w:p><w:pPr><w:spacing w:after="{after}"/></w:pPr>{runs}</w:p>'

    order = doc.get("speaker_order", [])
    body = [para(run(doc["title"], bold=True, size=36), 160)]
    body += [para(run(f"{k}: ", bold=True, colour="555555", size=18) + run(v, colour="555555", size=18), 20)
             for k, v in _header_facts(doc)]
    body.append(para(run("Yellow = low-confidence wording; check against the audio.", italic=True,
                         colour="777777", size=18), 240))
    for turn in doc["turns"]:
        name = speaker_name(doc, turn.get("speaker"))
        label = turn.get("speaker")
        colour = SPEAKER_COLOURS[order.index(label) % len(SPEAKER_COLOURS)] if label in order else "333333"
        runs = (run(name or "Speaker", bold=True, colour=colour) if name else "") + \
            run(f"  [{ts(turn['start'])}]" + ("  (overlapping)" if turn.get("overlaps_previous") else ""),
                colour="888888", size=18)
        body.append(para(runs, 40))
        # same wording as the text export, with the [?...?] markers turned into highlighting
        pieces = re.split(r"(\[\?.*?\?\])", turn_text(doc, turn))
        text_runs = "".join(run(p[2:-2], highlight="yellow") if p.startswith("[?") else run(p) for p in pieces if p)
        body.append(para(text_runs, 200))
    ns = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    document = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {ns}><w:body>'
                + "".join(body) + '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1440" w:right="1440" '
                'w:bottom="1440" w:left="1440" w:header="720" w:footer="720" w:gutter="0"/></w:sectPr></w:body></w:document>')
    types = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
             '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
             '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
             '<Default Extension="xml" ContentType="application/xml"/>'
             '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.'
             'wordprocessingml.document.main+xml"/></Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
            'officeDocument" Target="word/document.xml"/></Relationships>')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", types)
        z.writestr("_rels/.rels", rels)
        z.writestr("word/document.xml", document)
    return buf.getvalue()


def export_all(doc: dict, out_dir: Path, stem: str, formats: list[str]) -> dict[str, str]:
    """Write the requested formats; returns {format: path}. JSON is always written because it
    is the editable master copy that speaker renaming works from."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    wanted = list(dict.fromkeys(list(formats) + ["json"]))
    for fmt in wanted:
        if fmt == "docx":
            path = out_dir / f"{stem}.docx"
            tmp = path.with_suffix(".docx.tmp")
            tmp.write_bytes(to_docx(doc))
            tmp.replace(path)
            written[fmt] = str(path)
            continue
        writer = _WRITERS.get(fmt)
        if not writer:
            continue
        path = out_dir / f"{stem}.{fmt}"
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(writer(doc), encoding="utf-8-sig" if fmt in ("txt", "srt") else "utf-8", newline="\n")
        tmp.replace(path)
        written[fmt] = str(path)
    return written
