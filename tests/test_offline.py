"""Offline tests (no GPU, no network): transcript assembly, exports, renaming, sample clips.

    .venv\\Scripts\\python.exe tests\\test_offline.py

Uses saved WhisperX output for the bundled 58-second recording of two people, plus the published text
they read and the measured moments where the voice changes (tests/sample.py).
"""
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import JobConfig  # noqa: E402
from app.exporters import export_all, to_srt, to_txt  # noqa: E402
from app.postprocess import build_document  # noqa: E402
from app.runner import rename_speakers  # noqa: E402
from app.samples import make_speaker_samples, write_speaker_check_page  # noqa: E402
from tests import sample  # noqa: E402
from tests.sample import AUDIO, BOUNDS  # noqa: E402

passed = failed = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global passed, failed
    if condition:
        passed += 1
        print(f"  ok    {name}")
    else:
        failed += 1
        print(f"  FAIL  {name}  {detail}")


def load_raw(diarization: list) -> dict:
    raw = sample.load_raw(diarization)
    for seg in raw["segments"]:               # mimic whisperx.assign_word_speakers
        for w in seg.get("words", []):
            if "start" not in w:
                continue
            mid = (w["start"] + w.get("end", w["start"])) / 2
            hit = [d for d in diarization if d["start"] <= mid < d["end"]]
            if hit:
                w["speaker"] = hit[0]["speaker"]
    return raw


truth = sample.speakers()

print("1. speaker turns from clean diarization")
cfg = JobConfig(input_path=str(AUDIO), num_speakers=2)
doc = build_document(cfg, load_raw(truth))
turns = doc["turns"]
check("six turns", len(turns) == 6, f"got {len(turns)}")
check("speakers alternate", [t["speaker"] for t in turns] == ["SPEAKER_00", "SPEAKER_01"] * 3)
check("turn 1 text", turns[0]["text"].startswith("I have a country house"), turns[0]["text"][:40])
check("turn 2 text", turns[1]["text"].startswith("A country house."), turns[1]["text"][:40])
check("turn 6 ends the recording", turns[5]["text"].rstrip().endswith("Belgrave Square?"), turns[5]["text"][-30:])
check("every recognized word is kept, in order", [w["word"] for t in turns for w in t["words"]]
      == [w["word"] for s in load_raw(truth)["segments"] for w in s["words"]])
check("each turn matches the line its reader spoke (word-sequence similarity of at least 0.85)",
      len(turns) == 6 and all(sample.likeness(t["text"], line) >= 0.85 for t, line in zip(turns, sample.TURNS)),
      str([round(sample.likeness(t["text"], line), 2) for t, line in zip(turns, sample.TURNS)]))
check("turn timestamps match the voice changes (within 0.6 s)",
      all(abs(t["start"] - b) < 0.6 for t, b in zip(turns, BOUNDS)),
      str([round(t["start"], 2) for t in turns]))
check("every word has start/end", all("start" in w and "end" in w for t in turns for w in t["words"]))
check("two speakers ordered by first appearance", doc["speaker_order"] == ["SPEAKER_00", "SPEAKER_01"])
check("default display names", [doc["speakers"][s]["display"] for s in doc["speaker_order"]] == ["Speaker 1", "Speaker 2"])

print("2. jittery diarization boundaries do not split sentences")
jitter = [dict(d) for d in truth]
for i in range(len(jitter) - 1):                # the next speaker "starts" 0.45 s early
    jitter[i]["end"] -= 0.45
    jitter[i + 1]["start"] -= 0.45
doc_j = build_document(cfg, load_raw(jitter))
check("still six turns", len(doc_j["turns"]) == 6, f"got {len(doc_j['turns'])}")
check("same wording per turn", [t["text"] for t in doc_j["turns"]] == [t["text"] for t in turns])

print("3. flags: untranscribed speech, crosstalk, overlap, low confidence")
extra = truth + [
    {"start": 3.0, "end": 4.6, "speaker": "SPEAKER_01"},      # talks over speaker 0, nothing transcribed
    {"start": 58.5, "end": 60.5, "speaker": "SPEAKER_00"},    # speech after the last word
]
raw_x = load_raw(truth)
raw_x["diarization"] = extra
next(s for s in raw_x["segments"] if len(s["words"]) >= 4)["words"][3]["score"] = 0.05   # one doubtful word
doc_x = build_document(cfg, raw_x)
notes = [n for t in doc_x["turns"] for n in t["notes"]]
check("crosstalk note recorded", any(n["kind"] == "crosstalk" and n["speaker"] == "SPEAKER_01" for n in notes), str(notes))
check("inaudible note recorded", any(n["kind"] == "inaudible" and n["speaker"] == "SPEAKER_00" for n in notes), str(notes))
txt_x = to_txt(doc_x)
check("crosstalk appears in TXT", "[crosstalk - Speaker 2" in txt_x)
check("inaudible appears in TXT", "[inaudible" in txt_x)
check("low-confidence word is bracketed", re.search(r"\[\?[^\]]+\?\]", txt_x) is not None)
check("uncertain count", doc_x["stats"]["uncertain_word_count"] == 1, str(doc_x["stats"]["uncertain_word_count"]))
over = [dict(d) for d in truth]
over[0]["end"] = BOUNDS[1] + 1.1                                         # speaker 0 keeps talking into turn 2
doc_o = build_document(cfg, load_raw(over))
tagged = [t for t in doc_o["turns"] if t.get("overlaps_previous")]
check("overlapping turn tagged", len(tagged) == 1 and tagged[0]["speaker"] == "SPEAKER_01", str(len(tagged)))
check("overlap shown in TXT", "(overlapping):" in to_txt(doc_o))
check("clean hand-overs are not tagged", not any(t.get("overlaps_previous") for t in turns))

print("4. prompt echo is never emitted as speech")
from app.config import VERBATIM_PROMPT  # noqa: E402

raw_e = load_raw(truth)
raw_e["segments"].append({"start": 60.0, "end": 65.0, "text": " " + VERBATIM_PROMPT, "words": []})
raw_e["segments"].append({"start": 66.0, "end": 70.0, "words": [],
                          "text": "Um, uh, like, you know, I mean, the roof on the north side is still leaking."})
body_e = to_txt(build_document(cfg, raw_e)).split("-" * 72)[-1]
check("echo removed", VERBATIM_PROMPT not in body_e)
check("real speech that merely contains the filler words is kept", "the roof on the north side" in body_e)

print("4b. completeness check: speech skipped by the prompted pass is restored")
from app.engine import reconcile_chunk, reconcile_passes  # noqa: E402

full = ("Good morning. Thanks for meeting with me today about the garden project at school. "
        "Of course. I have the inspection notes right here, so where would you like to start?")
dropped = "Um, of course. I have the inspection notes right here, so, uh, where would you like to start?"
text, restored, _ = reconcile_chunk(dropped, full)
check("skipped opening phrase is restored", text.startswith("Good morning. Thanks for meeting") and restored >= 13,
      f"restored={restored}: {text[:60]}")
check("filler words from the prompted pass survive the repair", "so, uh, where" in text, text[-60:])
check("nothing is duplicated", text.count("inspection notes") == 1 and text.count("Of course") + text.count("of course") == 1)
mid = "Let us begin with the third floor. Units 304 and 306."
mid_full = "Let us begin with the third floor. I think there were two units with water damage. Units 304 and 306."
text, restored, _ = reconcile_chunk(mid, mid_full)
check("skipped middle sentence is restored in place",
      text == mid_full and restored == 9, f"restored={restored}: {text}")
same = "Um, okay. And, uh, how long will the repair take?"
text, restored, agree = reconcile_chunk(same, "Okay. And how long will the repair take?")
check("a complete chunk is left exactly as the prompted pass wrote it", text == same and restored == 0 and agree > 0.8)
text, restored, _ = reconcile_chunk("", "About two weeks, maybe a little longer.")
check("an empty prompted chunk takes the unprompted text", text.startswith("About two weeks") and restored == 7)
prim = [{"start": 0.0, "end": 29.5, "text": " " + dropped, "avg_logprob": -0.2},
        {"start": 30.1, "end": 58.0, "text": " " + same, "avg_logprob": -0.3},
        {"start": 60.0, "end": 88.0, "text": " The weather was fine all week and the crew kept working.", "avg_logprob": -0.4}]
ref = [{"start": 0.0, "end": 29.5, "text": " " + full, "avg_logprob": -0.25},
       {"start": 30.1, "end": 58.0, "text": " Okay. And how long will the repair take?", "avg_logprob": -0.3},
       {"start": 60.0, "end": 88.0, "text": " Whether it was mine or theirs, the screw kept turning and jerking.", "avg_logprob": -0.9}]
merged, report = reconcile_passes(prim, ref, "en")
check("only the incomplete chunk is repaired", report["chunks_repaired"] == 1 and report["repairs"][0]["start"] == 0.0
      and merged[1]["text"] == prim[1]["text"], json.dumps(report))
check("repaired chunk keeps the more cautious confidence", merged[0]["avg_logprob"] == -0.25)
check("passes that disagree are reported for a manual check",
      [r["start"] for r in report["low_agreement"]] == [60.0], json.dumps(report["low_agreement"]))
check("...and their wording is never mixed together", merged[2]["text"] == prim[2]["text"], merged[2]["text"])
check("the report never contains transcript text", "morning" not in json.dumps(report))
doc_v = build_document(cfg, {**load_raw(truth), "stats": {"verification": report}})
check("completeness check is stated in the transcript header", "Completeness check: two passes compared" in to_txt(doc_v))

print("5. exports, sample clips and renaming")
tmp = Path(tempfile.mkdtemp(prefix="transcriber_test_"))
try:
    made = make_speaker_samples(doc, AUDIO, tmp)
    write_speaker_check_page(doc, tmp)
    check("sample clips cut for both speakers", made >= 2 and all(doc["speakers"][s]["samples"] for s in doc["speaker_order"]),
          f"made={made}")
    check("sample files exist", all((tmp / s["file"]).stat().st_size > 2000
                                    for sp in doc["speakers"].values() for s in sp["samples"]))
    out = export_all(doc, tmp, "demo", ["txt", "md", "json", "srt"])
    check("four files written", sorted(out) == ["json", "md", "srt", "txt"] and all(Path(p).exists() for p in out.values()))
    data = json.loads(Path(out["json"]).read_text(encoding="utf-8"))
    check("JSON has word-level timestamps", all(isinstance(w["start"], float) for t in data["turns"] for w in t["words"]))
    srt = Path(out["srt"]).read_text(encoding="utf-8-sig")
    times = re.findall(r"(\d\d):(\d\d):(\d\d),(\d\d\d) --> (\d\d):(\d\d):(\d\d),(\d\d\d)", srt)
    spans = [(int(a) * 3600 + int(b) * 60 + int(c) + int(d) / 1000, int(e) * 3600 + int(f) * 60 + int(g) + int(h) / 1000)
             for a, b, c, d, e, f, g, h in times]
    check("SRT cues are ordered and non-overlapping", len(spans) >= 6 and all(s < e for s, e in spans)
          and all(spans[i][1] <= spans[i + 1][0] + 1e-6 for i in range(len(spans) - 1)), str(spans[:4]))
    check("SRT lines fit subtitle width", all(len(line) <= 45 for line in srt.splitlines()))
    rename_speakers(Path(out["json"]), {"SPEAKER_00": "Sam", "SPEAKER_01": "Alex"})
    txt = Path(out["txt"]).read_text(encoding="utf-8-sig")
    md = Path(out["md"]).read_text(encoding="utf-8")
    srt2 = Path(out["srt"]).read_text(encoding="utf-8-sig")
    data2 = json.loads(Path(out["json"]).read_text(encoding="utf-8"))
    check("names in TXT", "] Sam:" in txt and "] Alex:" in txt and "Speaker 1" not in txt)
    check("names in Markdown", "**Sam**" in md and "**Alex**" in md)
    check("names in SRT", "Sam:" in srt2 and "Alex:" in srt2)
    check("names in JSON, labels kept", data2["turns"][0]["speaker_name"] == "Sam" and data2["turns"][0]["speaker"] == "SPEAKER_00")
    check("names applied to every turn", all(t["speaker_name"] in ("Sam", "Alex") for t in data2["turns"]))
    rename_speakers(Path(out["json"]), {"SPEAKER_00": "Alex", "SPEAKER_01": "Sam"})   # swap back: reversible
    txt3 = Path(out["txt"]).read_text(encoding="utf-8-sig")
    check("renaming is reversible", txt3.index("] Alex:") < txt3.index("] Sam:"))
    no_spk = build_document(JobConfig(input_path=str(AUDIO), diarize=False), load_raw([]))
    check("no-diarization transcript still exports", "country house" in to_txt(no_spk) and to_srt(no_spk).strip() != "")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("6. who said it: missed speech, wrong phrases, stray words")
from app.speakers import compute_voice_track, label_words, voice_scores  # noqa: E402

A, B = "SPEAKER_00", "SPEAKER_01"


def say(text: str, start: float, sent: int, pace: float = 0.3) -> list:
    """Words spoken back to back from `start`, one every `pace` seconds."""
    return [{"text": t, "start": round(start + i * pace, 2), "end": round(start + i * pace + pace - 0.05, 2), "sent": sent}
            for i, t in enumerate(text.split())]


def track(*spans) -> dict:
    """A voice track that sounds like A everywhere except in the (start, end) spans, which sound like B."""
    scores = []
    for i in range(240):                               # 60 s in 0.25 s steps
        mid = i * 0.25 + 0.75
        scores.append([0.05, 0.7] if any(a <= mid < b for a, b in spans) else [0.7, 0.05])
    return {"window": 1.5, "hop": 0.25, "speakers": [A, B], "scores": scores}


def labels(words) -> str:
    return "".join("A" if w["speaker"] == A else "B" for w in words)


# -- the detector hears nobody for a whole answer (really B's); the voice track knows better
rows = [{"start": 0.0, "end": 3.0, "speaker": A}, {"start": 12.0, "end": 15.0, "speaker": A}]
words = say("So how did you find us?", 0.1, 0) + say("A friend told me about the opening last spring.", 4.0, 1) \
    + say("That is great to hear.", 12.1, 2)
ws = [dict(w) for w in words]
got = label_words(ws, rows)
check("without a voice track, missed speech can only copy its neighbour",
      got["undetected_words"] == 9 and labels(ws) == "A" * 20, labels(ws))
ws = [dict(w) for w in words]
got = label_words(ws, rows, voice=track((3.5, 11.5)))
check("missed speech is labelled by voice", labels(ws) == "AAAAAA" + "B" * 9 + "AAAAA", labels(ws))
check("...and counted", got["voice_labelled_words"] == 9 and got["undetected_words"] == 9, str(got))

# -- the detector gives a whole phrase to the wrong person
rows = [{"start": 0.0, "end": 20.0, "speaker": A}]
words = say("Tell me about yourself.", 0.1, 0) + say("Sure, I started out as a field technician.", 4.0, 1) \
    + say("Good.", 12.0, 2)
ws = [dict(w) for w in words]
got = label_words(ws, rows, voice=track((3.6, 7.0)))
check("a phrase in the other voice is moved to that speaker", labels(ws) == "AAAA" + "B" * 8 + "A", labels(ws))
check("...and counted", got["voice_corrected_words"] == 8, str(got))
ws = [dict(w) for w in say("Tell me more about that, okay, yes, and then what happened next?", 0.1, 0)]
label_words(ws, rows, voice=track((1.55, 1.9)))
check("one word is too short for the voice track to overrule the detector", labels(ws) == "A" * 12, labels(ws))

# -- the aligner stretches the last word before a pause into the next speaker's turn
rows = [{"start": 0.0, "end": 2.0, "speaker": A}, {"start": 2.0, "end": 6.0, "speaker": B}]
ws = say("Can you describe that,", 0.1, 0) + [{"text": "please?", "start": 1.35, "end": 3.2, "sent": 0}] \
    + say("Of course I can.", 3.4, 1)
label_words(ws, rows)
check("a stretched last word stays with its sentence", labels(ws) == "AAAAA" + "BBBB", labels(ws))

# -- no punctuation: a real answer inside a run-on "sentence" must not be swallowed
rows = [{"start": 0.0, "end": 9.0, "speaker": A}, {"start": 9.0, "end": 12.6, "speaker": B},
        {"start": 12.6, "end": 16.0, "speaker": A}]
ws = say("so that is everything i wanted to cover today about the garden and the three sheds we keep there", 0.1, 0, 0.45) \
    + say("okay sam do you have any questions for me today", 9.1, 0, 0.35) + say("yes i do have a couple of them", 12.7, 0, 0.4)
label_words(ws, rows)
check("a long run by the other speaker survives inside an unpunctuated sentence",
      labels(ws) == "A" * 19 + "B" * 10 + "A" * 8, labels(ws))
ws = say("I worked there for about", 0.1, 0) + say("ten", 1.65, 0) + say("years before moving on.", 2.0, 0)
label_words(ws, [{"start": 0.0, "end": 1.6, "speaker": A}, {"start": 1.6, "end": 1.95, "speaker": B},
                 {"start": 1.95, "end": 4.0, "speaker": A}])
check("a one-word blip inside a sentence is absorbed", labels(ws) == "A" * 10, labels(ws))

# -- a "speaker" made of half a second of noise and no words
ghost = truth + [{"start": 20.0, "end": 20.5, "speaker": "SPEAKER_02"}]
doc_g = build_document(cfg, load_raw(ghost))
check("a speaker with no words and a moment of sound is dropped", doc_g["speaker_order"] == ["SPEAKER_00", "SPEAKER_01"]
      and all(r["speaker"] != "SPEAKER_02" for r in doc_g["diarization"]), str(doc_g["speaker_order"]))

# -- building the voice track from window embeddings (a made-up 2-D "voice model")
import numpy as np  # noqa: E402

SR = 100                                               # toy sample rate: A is +1, B is -1, silence 0
signal = np.zeros(60 * SR, dtype=np.float32)
signal[0:1000], signal[1000:2000], signal[2000:3000], signal[3200:4200] = 1.0, -1.0, 1.0, -1.0


def toy_embed(batch):
    pos, neg = np.clip(batch, 0, None).mean(axis=1), np.clip(-batch, 0, None).mean(axis=1)
    return np.stack([pos, neg], axis=1) + 1e-3


heard = [{"start": 0.0, "end": 10.0, "speaker": A}, {"start": 10.0, "end": 20.0, "speaker": B},
         {"start": 20.0, "end": 30.0, "speaker": A}]            # 32-42 s: B speaks, the detector hears nobody
vt = compute_voice_track(toy_embed, signal, SR, heard, heard, [A, B])
check("voice track covers the recording in overlapping windows",
      vt is not None and vt["speakers"] == [A, B] and abs(len(vt["scores"]) - 60 / 0.25) < 8, str(vt and len(vt["scores"])))
at36 = vt["scores"][int((36.0 - 0.75) / 0.25)]
check("it recognises a voice where the detector heard nobody", at36[1] - at36[0] > 0.5, str(at36))
ws = say("this whole answer was never heard by the detector at all", 33.0, 0, 0.5)
label_words(ws, heard, heard, vt)
check("...so those words go to the right speaker", labels(ws) == "B" * 11, labels(ws))
check("one voice alone needs no voice track", compute_voice_track(toy_embed, signal, SR, heard[:1], heard[:1], [A]) is None)
check("too few clean windows falls back to the detector's own voiceprint",
      voice_scores([0.0, 0.25], [[1.0, 0.0], [0.0, 1.0]], [], [], [A, B], centroids=[[1.0, 0.0], [0.0, 1.0]])["scores"]
      == [[1.0, 0.0], [0.0, 1.0]])

# -- Re-detect speakers in the editor uses the same rules
from app.project import Project  # noqa: E402

tmp = Path(tempfile.mkdtemp(prefix="transcriber_test_"))
try:
    out = export_all(build_document(cfg, load_raw(truth)), tmp, "demo", ["json"])
    project = Project.open(Path(out["json"]))
    text_before = [w["word"] for t in project.turns for w in t["words"]]
    deaf = [r for r in truth if r["start"] != BOUNDS[1]]           # the detector misses the whole second turn
    project.apply_diarization(deaf, num_speakers=2)
    check("re-detect without a voice track: the missed turn is swallowed by a neighbour",
          len(project.turns) < 6, str(len(project.turns)))
    project.undo()
    b_spans = [(BOUNDS[i], BOUNDS[i + 1]) for i in (1, 3, 5)]
    project.apply_diarization(deaf, num_speakers=2, exclusive=deaf, voice=track(*b_spans))
    check("re-detect with a voice track: the missed turn gets its own speaker back",
          [t["speaker"] for t in project.turns] == [A, B] * 3, str([t["speaker"] for t in project.turns]))
    check("...every word is kept", [w["word"] for t in project.turns for w in t["words"]] == text_before)
    check("...and the count is recorded", project.doc["stats"]["speaker_check"]["voice_labelled_words"] >= 10,
          str(project.doc["stats"].get("speaker_check")))
    check("talk time includes speech the detector missed",
          project.doc["speakers"][B]["talk_time_sec"] > sum(r["end"] - r["start"] for r in deaf if r["speaker"] == B) + 2)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("7. re-detect from the dashboard: the transcript files follow")
import ctypes  # noqa: E402
import zipfile  # noqa: E402

from app.project import detection_mode  # noqa: E402
from app.runner import FilesBusyError, redetect_project, redetect_transcript  # noqa: E402


def docx_text(path) -> str:
    with zipfile.ZipFile(path) as z:
        return re.sub(r"<[^>]+>", " ", z.read("word/document.xml").decode("utf-8"))


check("how the speakers were counted is read from the transcript",
      detection_mode(doc["settings"]) == ("exact", "the count was set to 2")
      and detection_mode({"diarized": True, "requested_speakers": None})[0] == "auto"
      and detection_mode({"diarized": True, "min_speakers": 2, "max_speakers": 4}) == ("range", "the count was set to between 2 and 4")
      and detection_mode({"diarized": False}) == (None, ""), str(detection_mode(doc["settings"])))
tmp = Path(tempfile.mkdtemp(prefix="transcriber_test_"))
try:
    doc7 = build_document(cfg, load_raw(truth))
    make_speaker_samples(doc7, AUDIO, tmp)
    write_speaker_check_page(doc7, tmp)
    out = export_all(doc7, tmp, "demo", ["txt", "md", "json", "srt", "docx"])
    master = Path(out["json"])
    rename_speakers(master, {A: "Sam", B: "Alex"})
    check("renaming rewrites the Word file too", "Sam" in docx_text(out["docx"]) and "Alex" in docx_text(out["docx"]))
    words_before = [w["word"] for t in doc7["turns"] for w in t["words"]]
    # when two voices become one, the name of the one who spoke more is the one that is kept
    more = max((A, B), key=lambda x: doc7["speakers"][x]["talk_time_sec"])
    kept, gone = ("Sam", "Alex") if more == A else ("Alex", "Sam")

    one = [{"start": 0.0, "end": BOUNDS[-1], "speaker": A}]
    r = redetect_transcript(master, {"diarization": one}, {"num_speakers": 1}, AUDIO)
    data = json.loads(master.read_text(encoding="utf-8"))
    check("two speakers become one", r["speakers"] == 1 and r["before"] == 2 and data["speaker_order"] == [A]
          and {t["speaker"] for t in data["turns"]} == {A}, str(r))
    check("...every word is kept", [w["word"] for t in data["turns"] for w in t["words"]] == words_before)
    check("...the name of the one who spoke more is kept", data["speakers"][A]["name"] == kept,
          str(data["speakers"][A].get("name")))
    txt = Path(out["txt"]).read_text(encoding="utf-8-sig")
    check("...text, Markdown, subtitles and Word are rewritten",
          f"] {kept}:" in txt and gone not in txt and gone not in Path(out["md"]).read_text(encoding="utf-8")
          and gone not in Path(out["srt"]).read_text(encoding="utf-8-sig") and gone not in docx_text(out["docx"])
          and kept in docx_text(out["docx"]))
    clips = sorted(f.name for f in (tmp / "speaker_samples").glob("*.wav"))
    check("...the other speaker's clips are gone and new ones are cut",
          clips and all(c.startswith(A) for c in clips) and data["speakers"][A]["samples"]
          and gone not in (tmp / "speaker_check.html").read_text(encoding="utf-8"), str(clips))
    check("...and the transcript records that the count was set", detection_mode(data["settings"])[0] == "exact"
          and data["settings"]["requested_speakers"] == 1)

    r = redetect_transcript(master, {"diarization": truth, "diarization_exclusive": truth}, {}, AUDIO)
    data = json.loads(master.read_text(encoding="utf-8"))
    check("back to automatic: both voices return", r["speakers"] == 2 and r["before"] == 1
          and [t["speaker"] for t in data["turns"]] == [A, B] * 3 and detection_mode(data["settings"])[0] == "auto",
          str([t["speaker"] for t in data["turns"]]))
    other = B if more == A else A
    check("...the name goes back to the voice it belonged to, the other has none",
          data["speakers"][more]["name"] == kept and not data["speakers"][other]["name"],
          str({x: data["speakers"][x].get("name") for x in (A, B)}))
    check("...clips for both speakers again", all(data["speakers"][x]["samples"] for x in (A, B)))
    check("no editor project is created on the way", not list(tmp.glob("*.ltproj")) and not list(tmp.glob("*.original.json")))

    # a file that is open in Word: nothing at all is rewritten
    if sys.platform == "win32":
        kernel = ctypes.windll.kernel32
        kernel.CreateFileW.restype = ctypes.c_void_p
        handle = kernel.CreateFileW(str(out["docx"]), 0x80000000, 0, None, 3, 0, None)      # read, share with nobody
        before = {f: Path(out[f]).read_bytes() for f in ("txt", "md", "json", "srt")}
        try:
            redetect_transcript(master, {"diarization": one}, {"num_speakers": 1}, AUDIO)
            refused = ""
        except FilesBusyError as exc:
            refused = str(exc)
        finally:
            kernel.CloseHandle(ctypes.c_void_p(handle))
        check("a Word file that is open stops the rewrite before it starts",
              "demo.docx is open" in refused and all(Path(out[f]).read_bytes() == b for f, b in before.items()), refused)
    else:
        print("  SKIP  exclusive Word file lock requires Windows")

    # a transcript that was opened in the editor: its corrections live in a project file, which
    # gets the same speakers while the transcript files are re-labelled as usual
    proj = Project.open(master)
    proj.set_turn_text(0, "Corrected by hand " + proj.turns[0]["text"])
    proj.rename_speaker(B, "Robin")
    proj.save()
    corrected = [w["word"] for t in proj.turns for w in t["words"]]
    saved = proj.path.read_bytes()
    r = redetect_transcript(master, {"diarization": one}, {"num_speakers": 1}, AUDIO)
    data = json.loads(master.read_text(encoding="utf-8"))
    check("a transcript with editor corrections is re-labelled like any other",
          r["speakers"] == 1 and len(data["speaker_order"]) == 1 and proj.path.read_bytes() == saved, str(r))
    r = redetect_project(proj.path, {"diarization": one}, {"num_speakers": 1})
    again = Project.open(proj.path)
    check("...and the editor's copy gets the same speakers, with its corrections kept",
          r["speakers"] == 1 and r["before"] == 2 and again.doc["speaker_order"] == [A]
          and [w["word"] for t in again.turns for w in t["words"]] == corrected
          and corrected[:3] == ["Corrected", "by", "hand"], str(r))
    backup = Path(r["backup"])
    check("...the editor's copy as it was is kept next to it",
          backup.name == "demo.before-redetect.ltproj" and backup.read_bytes() == saved
          and len(Project.open(backup).doc["speaker_order"]) == 2, backup.name)
    try:
        redetect_transcript(master.with_name("other.json"), {"diarization": []}, {}, AUDIO)
    except Exception as exc:
        check("a missing transcript is an error, not a new file", not master.with_name("other.json").exists(), str(exc))
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
