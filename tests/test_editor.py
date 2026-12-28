"""Functional test of the editor on a real transcript and its recording.

    .venv\\Scripts\\python.exe tests\\test_editor.py [transcript.json] [--screens <folder>] [--no-gpu]

Without an argument it uses the transcript of the bundled public-domain recording; it never picks one
from the output folder. It drives the real window (kept off-screen), really plays the audio through
the sound device, and works on a copy of the transcript in a temporary folder, so your project is
not touched, and neither are your settings. The recording is only read; its fingerprint is checked
at the end.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
tmp = Path(tempfile.mkdtemp(prefix="editor_test_"))
os.environ["TRANSCRIBER_SETTINGS_FILE"] = str(tmp / "settings.json")    # never the real preferences
os.environ.setdefault("QT_SCALE_FACTOR", "1.25")       # a scaled screen, where a blurred waveform would show

from PySide6.QtCore import QEventLoop, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QFont, QTextCursor  # noqa: E402
from PySide6.QtMultimedia import QMediaPlayer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from app import theme  # noqa: E402
from app.editor import EditorWindow, clock  # noqa: E402
from app.gui import QSS  # noqa: E402
from app.project import Project, doc_from_whisperx  # noqa: E402
from tests.sample import write_transcript  # noqa: E402

args = sys.argv[1:]
screens = Path(args[args.index("--screens") + 1]) if "--screens" in args else None
use_gpu = "--no-gpu" not in args
positional = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] != "--screens")]
passed = failed = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global passed, failed
    if condition:
        passed += 1
        print(f"  ok    {name}")
    else:
        failed += 1
        print(f"  FAIL  {name}  {detail}")


def wait(ms: int) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def wait_until(predicate, timeout_ms: int) -> bool:
    end = time.time() + timeout_ms / 1000
    while time.time() < end:
        if predicate():
            return True
        wait(50)
    return predicate()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


source_json = Path(positional[0]) if positional else write_transcript(tmp / "source")
work_json = tmp / source_json.name
shutil.copy2(source_json, work_json)
source_doc = json.loads(source_json.read_text(encoding="utf-8"))
audio = Path(source_doc["source"]["path"])
audio_hash = sha(audio)
print(f"transcript: {source_json.name}\nrecording:  {audio}  ({source_doc['source'].get('duration_sec', 0):.0f} s)")

app = QApplication(sys.argv[:1])
app.setStyle("Fusion")
f = QFont("Segoe UI")
f.setPointSize(10)
app.setFont(f)
theme.apply(app, QSS, "light")

try:
    print("1. project")
    project = Project.open(work_json)
    check("project file created next to the transcript", project.path.exists() and project.path.suffix == ".ltproj")
    check("untouched copy of the machine transcript kept", project.original.exists()
          and project.original.read_bytes() == source_json.read_bytes())
    n_turns, n_words = len(project.turns), sum(len(t["words"]) for t in project.turns)
    check("all turns and words loaded", n_turns == len(source_doc["turns"]) and n_words > 50, f"{n_turns} turns")

    win = EditorWindow(project, QSS)
    win.setAttribute(Qt.WA_DontShowOnScreen, True)
    win.show()
    wait(1200)
    check("waveform drawn from the recording", win.wave.peaks is not None and len(win.wave.peaks) > 1000
          and float(abs(win.wave.peaks).max()) > 0.05, str(None if win.wave.peaks is None else len(win.wave.peaks)))
    drawn, scale = win.wave._render(), win.wave.devicePixelRatioF()
    check("waveform drawn in real screen pixels, so it is sharp", scale > 1 and drawn.devicePixelRatio() == scale
          and drawn.width() == round(win.wave.width() * scale), f"{drawn.width()} pixels for {win.wave.width()} x {scale}")
    check("the length is shown before anything is played", win.lbl_time.text() == f"00:00.0 / {clock(project.duration)}"
          and project.duration > 1, win.lbl_time.text())
    check("transcript shows every turn", win.text.document().blockCount() == 2 * n_turns,
          f"{win.text.document().blockCount()} blocks")
    if screens:
        screens.mkdir(parents=True, exist_ok=True)

    print("2. synchronized playback (real audio)")
    win.audio_out.setVolume(0.0)             # really plays, just silently
    win.seek(0.0)
    win.toggle_play()
    started = wait_until(lambda: win.player.playbackState() == QMediaPlayer.PlayingState and win.position() > 0.2, 8000)
    check("playback starts", started, win.player.errorString())
    t0, p0 = time.time(), win.position()
    samples = []
    while time.time() - t0 < 4.0:
        wait(100)
        pos = win.position()
        turn, word = win._current
        if turn >= 0:
            # The window redraws every 33 ms, so between two redraws the audio may already be a word
            # further on. The highlight has to match the position on show, and that has to be recent.
            w, shown = win.project.turns[turn]["words"][word], win.wave.position
            samples.append((pos, w["start"], (turn, word) == win.word_at_time(shown) and abs(pos - shown) < 0.15))
    advanced = win.position() - p0
    check("audio position advances in real time", 3.2 < advanced < 4.8, f"advanced {advanced:.2f} s in 4 s")
    check("a word is highlighted while playing", len(samples) >= 20, f"{len(samples)} samples")
    check("highlighted word is the one being spoken", bool(samples) and all(ok for _, _, ok in samples)
          and all(start <= pos + 0.05 for pos, start, _ in samples), str([x for x in samples if not x[2]][:3] or samples[:3]))
    check("highlight is visible in the transcript", len(win.text.extraSelections()) == 1)
    check("waveform playhead follows", abs(win.wave.position - win.position()) < 0.3)
    if screens:
        win.grab().save(str(screens / "editor_light_playing.png"))
    win.cmb_speed.setCurrentIndex(win.cmb_speed.findData(2.0))
    wait(400)
    t0, p0 = time.time(), win.position()
    wait(2000)
    rate = (win.position() - p0) / (time.time() - t0)
    check("2x playback speed really doubles the pace", 1.6 < rate < 2.4, f"measured {rate:.2f}x")
    win.cmb_speed.setCurrentIndex(win.cmb_speed.findData(1.0))
    win.toggle_play()
    wait(300)
    check("pause stops playback", win.player.playbackState() != QMediaPlayer.PlayingState)

    print("3. click a word to jump there")
    target_turn = min(len(project.turns) - 1, max(3, len(project.turns) // 2))
    target_word = min(2, len(project.turns[target_turn]["words"]) - 1)
    target = project.turns[target_turn]["words"][target_word]
    cursor = win.text.word_cursor(target_turn, target_word)
    win.text.setTextCursor(QTextCursor(cursor.block()))
    win.text.ensureCursorVisible()
    wait(100)
    rect = win.text.cursorRect(cursor)
    QTest.mouseClick(win.text.viewport(), Qt.LeftButton, Qt.NoModifier, rect.center())
    ok = wait_until(lambda: abs(win.position() - target["start"]) < 0.25, 4000)
    check("clicking a word seeks the audio to it", ok, f"wanted {target['start']:.2f}, at {win.position():.2f}")
    check("the clicked word is highlighted", win._current == (target_turn, target_word), str(win._current))
    win.wave.seekRequested.emit(project.turns[1]["start"])
    check("clicking the waveform seeks too", wait_until(lambda: abs(win.position() - project.turns[1]["start"]) < 0.25, 4000))

    print("4. correcting text")
    edit_turn = target_turn
    before = [dict(w) for w in project.turns[edit_turn]["words"]]
    k = min(1, len(before) - 1)
    c = win.text.word_cursor(edit_turn, k)
    win.text.setTextCursor(c)
    QTest.keyClicks(win.text, "CORRECTED")
    wait(1100)                               # typing is committed after a short pause
    after = project.turns[edit_turn]["words"]
    check("typed correction reaches the project", after[k]["word"] == "CORRECTED" and after[k].get("edited"),
          after[k]["word"])
    check("corrected word keeps its place in the audio", after[k]["start"] == before[k]["start"])
    check("untouched words keep exact timing and confidence",
          all(a == b for i, (a, b) in enumerate(zip(after, before)) if i != k) and len(after) == len(before))
    c = win.text.word_cursor(edit_turn, len(after) - 1)
    c.setPosition(c.selectionEnd())
    win.text.setTextCursor(c)
    QTest.keyClicks(win.text, " extra words")
    wait(1100)
    after2 = project.turns[edit_turn]["words"]
    check("inserted words get timestamps", len(after2) == len(before) + 2 and after2[-1]["word"] == "words"
          and after2[-2]["start"] >= after2[-3]["start"], str([w["word"] for w in after2[-3:]]))
    head = QTextCursor(win.text.document().findBlockByNumber(edit_turn * 2))
    win.text.setTextCursor(head)
    header_before = head.block().text()
    QTest.keyClicks(win.text, "zzz")
    wait(200)
    check("speaker lines cannot be typed over", win.text.document().findBlockByNumber(edit_turn * 2).text() == header_before)
    win.undo()
    win.undo()
    check("undo restores the original wording", project.turns[edit_turn]["words"] == before)
    win.redo()
    check("redo re-applies the correction", project.turns[edit_turn]["words"][k]["word"] == "CORRECTED")
    win.undo()

    print("5. search and replace")
    win.show_find()
    probe = next(w["word"].strip(".,?!") for t in project.turns for w in t["words"] if len(w["word"].strip(".,?!")) > 5)
    win.ed_find.setText(probe)
    check("find locates text", win.find_next() and win.text.textCursor().selectedText().lower() == probe.lower(), probe)
    total = sum(" ".join(w["word"] for w in t["words"]).lower().count(probe.lower()) for t in project.turns)
    win.ed_replace.setText("REPLACED")
    n = win.replace_all()
    left = sum(" ".join(w["word"] for w in t["words"]).lower().count(probe.lower()) for t in project.turns)
    check("replace all changes every occurrence", n == total and left == 0, f"{n} of {total}, {left} left")
    win.undo()
    check("replace all can be undone", sum(len(t["words"]) for t in project.turns) == n_words)

    print("6. speakers")
    order = list(project.doc["speaker_order"])
    if len(order) >= 2:
        a, b = order[0], order[1]
        win.rename_speaker(a, "Renamed Person")
        header = win.text.document().findBlockByNumber(next(i for i, t in enumerate(project.turns) if t["speaker"] == a) * 2).text()
        check("rename shows in the transcript", header.startswith("Renamed Person"), header)
        idx = next(i for i, t in enumerate(project.turns) if t["speaker"] == b)
        win.assign_turn(idx, a)
        check("a turn can be reassigned", project.turns[idx]["speaker"] == a)
        win.undo()
        colours = {win.text._colour(a).name(), win.text._colour(b).name()}
        check("speakers have different colours", len(colours) == 2, str(colours))
        new = win.add_speaker()
        win.assign_turn(idx, new)
        check("a new speaker can be added and used", project.turns[idx]["speaker"] == new and new in project.doc["speakers"])
        win.merge_speakers(new, b)
        check("merging removes the extra speaker", new not in project.doc["speakers"] and project.turns[idx]["speaker"] == b)
        words_before = sum(len(t["words"]) for t in project.turns)
        win.merge_speakers(b, a)
        check("merging two speakers keeps every word", list(project.doc["speaker_order"]) == [a]
              and sum(len(t["words"]) for t in project.turns) == words_before
              and all(t["speaker"] == a for t in project.turns))
        win.undo()
        check("merge can be undone", list(project.doc["speaker_order"])[:2] == [a, b])
    split_at = next(i for i, t in enumerate(project.turns) if len(t["words"]) >= 6)
    count = len(project.turns)
    win._split(split_at, 3)
    check("a turn can be split", len(project.turns) == count + 1 and len(project.turns[split_at]["words"]) == 3)
    win._join(split_at + 1)
    check("and joined again", len(project.turns) == count)

    print("7. saving, reopening, exporting")
    c = win.text.word_cursor(0, 0)
    win.text.setTextCursor(c)
    QTest.keyClicks(win.text, "PERSISTED")
    saved = wait_until(lambda: not project.dirty and project.turns[0]["words"][0]["word"] == "PERSISTED", 6000)
    check("corrections are autosaved without pressing Save", saved)
    reopened = Project.open(work_json)       # opening the transcript again must land on the project
    check("reopening restores corrections without reprocessing",
          reopened.turns[0]["words"][0]["word"] == "PERSISTED" and reopened.path == project.path)
    if len(order) >= 2:
        check("speaker rename persisted", reopened.doc["speakers"][order[0]]["name"] == "Renamed Person")
    check("machine transcript still untouched", project.original.read_bytes() == source_json.read_bytes())
    out = win.export_to(tmp / "export", ["txt", "md", "json", "srt", "docx"])     # the Export button's own code path
    check("export reports where the files went", "Exported 5 file(s)" in win.statusBar().currentMessage(),
          win.statusBar().currentMessage())
    check("five formats exported", sorted(out) == ["docx", "json", "md", "srt", "txt"]
          and all(Path(p).stat().st_size > 200 for p in out.values()), str(sorted(out)))
    with zipfile.ZipFile(out["docx"]) as z:
        doc_xml = z.read("word/document.xml").decode("utf-8")
        check("DOCX is a valid Word package with the corrected text",
              z.testzip() is None and "PERSISTED" in doc_xml and "[Content_Types].xml" in z.namelist())
    import xml.dom.minidom

    xml.dom.minidom.parseString(doc_xml)
    check("DOCX XML is well-formed", True)
    check("exports carry the correction", "PERSISTED" in Path(out["txt"]).read_text(encoding="utf-8-sig")
          and "PERSISTED" in Path(out["srt"]).read_text(encoding="utf-8-sig"))

    print("8. dark theme")
    win.toggle_theme()
    wait(300)
    check("dark theme applies", theme.is_dark(win.theme_name) and app.palette().window().color().lightness() < 60)
    if screens:
        win.seek(project.turns[2]["start"] + 0.2)
        wait(300)
        win.grab().save(str(screens / "editor_dark.png"))
    win.toggle_theme()
    wait(200)
    check("and switches back", not theme.is_dark(win.theme_name) and app.palette().window().color().lightness() > 200)

    print("9. importing a plain WhisperX result")
    wx = {"language": "en", "segments": [
        {"start": 0.0, "end": 2.0, "text": " Hello there.", "speaker": "SPEAKER_00",
         "words": [{"word": "Hello", "start": 0.1, "end": 0.5, "score": 0.9}, {"word": "there.", "start": 0.6, "end": 1.0, "score": 0.8}]},
        {"start": 2.5, "end": 4.0, "text": " Hi.", "speaker": "SPEAKER_01", "words": [{"word": "Hi.", "start": 2.6, "end": 2.9, "score": 0.7}]}]}
    wx_path = tmp / "whisperx_result.json"
    wx_path.write_text(json.dumps(wx), encoding="utf-8")
    imported = Project.open(wx_path)
    check("WhisperX JSON becomes an editable project", len(imported.turns) == 2 and imported.turns[0]["words"][1]["word"] == "there."
          and imported.doc["speaker_order"] == ["SPEAKER_00", "SPEAKER_01"] and imported.path.exists())

    if use_gpu:
        print("10. re-transcribing a selection (real worker process, GPU)")
        pick = next(i for i, t in enumerate(project.turns) if 4.0 <= t["end"] - t["start"] <= 25.0 and len(t["words"]) >= 8)
        t = project.turns[pick]
        old_words = [w["word"] for w in t["words"]]
        win.wave.set_selection((max(0.0, t["start"] - 0.2), t["end"] + 0.2))
        check("selection enables the button", win.btn_redo_sel.isEnabled())
        started = win.retranscribe_selection({"model": "large-v3", "beam_size": 8, "vocabulary": ""})
        responsive = 0
        end = time.time() + 180
        while win._redo_proc is not None and time.time() < end:
            wait(100)
            responsive += 1
        res = win.last_redo or {}
        check("worker finished", started and res.get("ok") is True, str(res))
        check("window stayed responsive while it ran", responsive > 20, f"{responsive} event-loop turns")
        new_words = [w["word"] for tt in project.turns for w in tt["words"] if w.get("redone")]
        import difflib

        ratio = difflib.SequenceMatcher(None, [w.lower().strip(".,?!") for w in old_words],
                                        [w.lower().strip(".,?!") for w in new_words]).ratio()
        check("new words replaced the old ones in place", len(new_words) >= len(old_words) * 0.6 and ratio > 0.6,
              f"{len(old_words)} -> {len(new_words)}, similarity {ratio:.2f}")
        check("new words carry timestamps inside the selection",
              all(t["start"] - 0.3 <= w["start"] <= t["end"] + 0.3 for tt in project.turns for w in tt["words"] if w.get("redone")))
        print(f"        ({res.get('seconds', 0):.0f} s; '{' '.join(old_words[:8])}...' -> '{' '.join(new_words[:8])}...')")
        win.undo()
        check("re-transcription can be undone", [w["word"] for w in project.turns[pick]["words"]] == old_words)

    print("11. re-detecting speakers")
    all_words = lambda: [w["word"] for tt in project.turns for w in tt["words"]]  # noqa: E731
    words_before, order_before = all_words(), list(project.doc["speaker_order"])
    # one voice is left, so it takes the name of the speaker who said more, whoever spoke first
    spoken = {s: sum(w["end"] - w["start"] for tt in project.turns if tt["speaker"] == s for w in tt["words"])
              for s in order_before}
    project.rename_speaker(max(spoken, key=spoken.get), "Alex")
    fake = [{"start": r["start"], "end": r["end"], "speaker": "SPEAKER_00"} for r in project.doc["diarization"]]
    found = project.apply_diarization(fake, num_speakers=1)
    check("fewer speakers: every word kept, one speaker left", found == 1 and all_words() == words_before
          and {t["speaker"] for t in project.turns} == {"SPEAKER_00"}, f"{found} speakers")
    check("a name moves to the matching voice", project.doc["speakers"]["SPEAKER_00"]["name"] == "Alex")
    project.undo()
    check("speaker re-detection can be undone", project.doc["speaker_order"] == order_before and all_words() == words_before)
    if use_gpu:
        for want in (1, 2):
            started = win.redetect_speakers({"num_speakers": want, "min_speakers": None, "max_speakers": None})
            end = time.time() + 300
            while win._spk_proc is not None and time.time() < end:
                wait(100)
            res = win.last_redetect or {}
            check(f"exact count {want}: worker finished with {want} speaker(s)",
                  started and res.get("ok") is True and res.get("speakers") == want, str(res))
            check(f"exact count {want}: text unchanged", all_words() == words_before)
        check("speakers panel shows the new speakers", win.spk.rowCount() == 2, str(win.spk.rowCount()))
        win.undo()
        win.undo()
        check("both re-detections undone", project.doc["speaker_order"] == order_before)

    win.close()
    check("recording is byte-for-byte unchanged", sha(audio) == audio_hash)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
