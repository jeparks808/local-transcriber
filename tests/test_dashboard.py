"""Functional test of the dashboard's Re-detect speakers on a real recording (GPU, 1 - 2 minutes).

    .venv\\Scripts\\python.exe tests\\test_dashboard.py [--screens <folder>]

Transcribes the bundled 58-second recording of two people into a temporary folder, then drives the
real window (kept off-screen): speakers are detected again with a set count, automatically,
cancelled half-way, and for a transcript that has corrections made in the editor (closed and open).
It all has to happen on the dashboard, with the progress shown the way a transcription shows it.
Your settings and your output folder are not touched; the recording is only read.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
tmp = Path(tempfile.mkdtemp(prefix="dashboard_test_"))
os.environ["TRANSCRIBER_SETTINGS_FILE"] = str(tmp / "settings.json")    # never the real preferences

from PySide6.QtCore import QEventLoop, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QFont  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from app import theme  # noqa: E402
from app.editor import SpeakersDialog  # noqa: E402
from app.gui import QSS, Job, MainWindow  # noqa: E402
from app.project import Project  # noqa: E402
from tests.sample import AUDIO  # noqa: E402

args = sys.argv[1:]
screens = Path(args[args.index("--screens") + 1]) if "--screens" in args else None
passed = failed = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global passed, failed
    passed, failed = passed + bool(condition), failed + (not condition)
    print(f"  {'ok  ' if condition else 'FAIL'}  {name}  {'' if condition else detail}")


def wait(ms: int) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def wait_until(predicate, timeout_ms: int) -> bool:
    waited = 0
    while waited < timeout_ms:
        if predicate():
            return True
        wait(100)
        waited += 100
    return bool(predicate())


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def monitors(worker: int | None = None) -> set[int]:
    """Process ids of every running nvidia-smi, or of those the process `worker` or one of its own
    child processes started (python.exe in a virtual environment starts the real Python)."""
    class Entry(ctypes.Structure):           # PROCESSENTRY32W
        _fields_ = [("size", wintypes.DWORD), ("usage", wintypes.DWORD), ("pid", wintypes.DWORD),
                    ("heap", ctypes.c_size_t), ("module", wintypes.DWORD), ("threads", wintypes.DWORD),
                    ("parent", wintypes.DWORD), ("priority", wintypes.LONG), ("flags", wintypes.DWORD),
                    ("exe", ctypes.c_wchar * 260)]
    kernel = ctypes.WinDLL("kernel32")
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.Process32FirstW.argtypes = kernel.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    listing, entry, running = kernel.CreateToolhelp32Snapshot(2, 0), Entry(), {}
    entry.size = ctypes.sizeof(Entry)
    more = kernel.Process32FirstW(listing, ctypes.byref(entry))
    while more:
        running[entry.pid] = (entry.parent, entry.exe.lower())
        more = kernel.Process32NextW(listing, ctypes.byref(entry))
    kernel.CloseHandle(listing)

    def ours(pid: int) -> bool:
        for _generation in range(4):
            pid = running.get(pid, (0, ""))[0]
            if pid == worker:
                return True
        return False
    return {pid for pid, (_parent, name) in running.items() if name == "nvidia-smi.exe" and (worker is None or ours(pid))}


def snap(window, name: str) -> None:
    if screens:
        screens.mkdir(parents=True, exist_ok=True)
        window.grab().save(str(screens / name))


audio_hash = sha(AUDIO)
win = None
try:
    print("1. a finished transcription (two speakers, count set to 2)")
    job_file = tmp / "job.json"
    job_file.write_text(json.dumps({
        "input_path": str(AUDIO), "output_dir": str(tmp), "model": "large-v3", "language": "en", "device": "cuda",
        "compute_type": "int8_float16", "batch_size": 4, "diarize": True, "num_speakers": 2}), encoding="utf-8")
    p = subprocess.run([sys.executable, "-m", "app.runner", str(job_file)], cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    events = [json.loads(line[8:]) for line in p.stdout.splitlines() if line.startswith("@@EVENT ")]
    final = next((e for e in reversed(events) if e["event"] in ("done", "error")), {})
    check("transcribed", final.get("ok") is True and not final.get("diarize_error"),
          str(final.get("error") or final.get("diarize_error") or p.stderr[-800:]))
    if not final.get("ok"):
        raise SystemExit("no transcript to work on")
    master = Path(final["json"])
    first = json.loads(master.read_text(encoding="utf-8"))
    words = [w["word"] for t in first["turns"] for w in t["words"]]
    A, B = first["speaker_order"]

    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    font = QFont("Segoe UI")
    font.setPointSize(10)
    app.setFont(font)
    theme.apply(app, QSS, "light")
    win = MainWindow()
    win.setAttribute(Qt.WA_DontShowOnScreen, True)
    win.resize(1500, 900)
    win.show()
    job = Job(AUDIO)
    job.status, job.progress, job.json_path, job.out_dir = "Done", 100.0, master, master.parent
    win.jobs.append(job)
    win._refresh_table()
    win._show_result(job)
    wait(300)

    print("2. the button and its choices")
    check("Re-detect speakers is offered for the finished transcript",
          win.btn_redetect.isEnabled() and win.btn_redetect.text() == "Re-detect speakers...")
    check("the Speakers tab says how they were counted", "2 speakers, the count was set to 2" in win.lbl_detect.text(),
          win.lbl_detect.text())
    dlg = SpeakersDialog(win, 2, first["settings"], in_editor=False)
    check("a count that was set opens on automatic", dlg.mode.currentData() == "auto"
          and dlg.options() == {"num_speakers": None, "min_speakers": None, "max_speakers": None}, str(dlg.options()))
    dlg = SpeakersDialog(win, 3, {"diarized": True, "requested_speakers": None}, in_editor=False)
    check("an automatic count opens on a number you set", dlg.mode.currentData() == "exact"
          and dlg.options()["num_speakers"] == 3, str(dlg.options()))
    snap(win, "dashboard-speakers.png")

    print("3. two speakers set to one (names typed but not applied yet)")
    win._name_edits[A].setText("Sam")
    win._name_edits[B].setText("Alex")
    check("detection starts", win.redetect_speakers({"num_speakers": 1}) is True)
    wait(400)
    check("while it listens: the button cancels, and Start and the editor wait",
          win.btn_redetect.text() == "Cancel detection" and win.btn_redetect.isEnabled()
          and not win.btn_start.isEnabled() and not win.btn_editor.isEnabled() and not win.btn_apply.isEnabled())
    check("progress is shown on the Speakers tab", win.bar_detect.isVisible()
          and win.lbl_detect.text().startswith("Detecting speakers again"), win.lbl_detect.text())
    check("...and the names and clips wait for the new speakers", not win.spk_table.isEnabled())
    check("the file list says what is happening", win.table.item(0, 2).text() == "Detecting speakers"
          and win.table.item(0, 3).text().endswith("%"), win.table.item(0, 2).text())
    check("the Progress panel names the file and the step",
          win.lbl_stage.text().startswith(AUDIO.name + "  -  Detecting speakers again")
          and "Elapsed 00:0" in win.lbl_time.text() and "Remaining about" in win.lbl_time.text(),
          win.lbl_stage.text() + " / " + win.lbl_time.text())
    wait_until(lambda: win._spk_ctx.get("stage") == "diarize" and (win._spk_ctx.get("pct") or 0) > 0, 180000)
    wait(600)                                               # one tick of the window's own clock
    chips = {k: c.text() for k, c in win.stage_chips.items()}
    check("the stages show it: words kept, speakers under way", chips["transcribe"].endswith("kept as it is")
          and chips["align"].endswith("kept as it is") and "so far" in chips["diarize"]
          and chips["export"].endswith("waiting"), str(chips))
    check("the bars move, in the Progress panel and on the Speakers tab",
          0 < win.bar_file.value() < 1000 and win.bar_file.value() == win.bar_detect.value() == win.bar_batch.value()
          and "listening for speakers" in win.lbl_stage.text(), f"{win.bar_file.value()} {win.lbl_stage.text()}")
    snap(win, "dashboard-detecting.png")
    wait_until(lambda: win._spk_proc is None, 240000)
    res = win.last_redetect or {}
    check("finished", res.get("ok") is True, str(res))
    data = json.loads(master.read_text(encoding="utf-8"))
    check("one speaker now (was two)", res.get("speakers") == 1 and res.get("before") == 2
          and len(data["speaker_order"]) == 1 and len({t["speaker"] for t in data["turns"]}) == 1, str(res))
    check("every word is kept", [w["word"] for t in data["turns"] for w in t["words"]] == words)
    name = data["speakers"][data["speaker_order"][0]].get("name")
    check("a name that was typed but not applied is not lost", name in ("Sam", "Alex"), str(name))
    txt = master.with_suffix(".txt").read_text(encoding="utf-8-sig")
    check("the transcript files are rewritten", f"] {name}:" in txt and txt.count("]") >= 1
          and not ({"Sam", "Alex"} - {name}).pop() in txt, txt[:300])
    clips = sorted(f.name for f in (master.parent / "speaker_samples").glob("*.wav"))
    check("new clips are cut for the one speaker", clips and all(c.startswith(data["speaker_order"][0]) for c in clips),
          str(clips))
    check("the window shows the result", win.spk_table.rowCount() == 1 and win.tabs.currentIndex() == 1
          and "1 speaker (was 2)" in win.lbl_detect.text() and name in win.txt_view.toPlainText()
          and win._name_edits[data["speaker_order"][0]].text() == name, win.lbl_detect.text())
    check("the buttons are back", win.btn_redetect.text() == "Re-detect speakers..." and win.btn_editor.isEnabled()
          and not win.bar_detect.isVisible() and win.spk_table.isEnabled())
    chips = {k: c.text() for k, c in win.stage_chips.items()}
    check("the Progress panel and the file list say it is finished",
          win.lbl_stage.text() == "Finished - speakers detected again: 1 speaker (was 2)"
          and win.bar_file.value() == 1000 and "Remaining 00:00" in win.lbl_time.text()
          and win.table.item(0, 2).text() == "Done" and win.table.item(0, 3).text() == "100%"
          and "done in" in chips["diarize"] and "done in" in chips["export"],
          win.lbl_stage.text() + " / " + str(chips))
    log_text = win.log_view.toPlainText()
    check("the activity log has each step with its time", "detecting speakers again (exactly 1)" in log_text
          and "Listening for speakers: " in log_text and "Rewriting the transcript files: " in log_text
          and "Speakers detected again: 1 speaker (was 2)" in log_text, log_text[-700:])
    check("no editor project appeared", not list(master.parent.glob("*.ltproj")))
    dlg = SpeakersDialog(win, 1, data["settings"], in_editor=False)
    check("next time the choice opens on automatic", dlg.mode.currentData() == "auto")

    print("4. back to automatic")
    check("detection starts", win.redetect_speakers({}) is True)
    wait_until(lambda: win._spk_proc is None, 240000)
    res = win.last_redetect or {}
    data = json.loads(master.read_text(encoding="utf-8"))
    turns = data["turns"]
    check("both voices are found again", res.get("ok") is True and res.get("speakers") == 2 and res.get("before") == 1
          and len(data["speaker_order"]) == 2, str(res))
    check("six alternating turns, as recorded", len(turns) == 6 and all(
        a["speaker"] != b["speaker"] for a, b in zip(turns, turns[1:])), str([t["speaker"] for t in turns]))
    check("every word is still there", [w["word"] for t in turns for w in t["words"]] == words)
    check("the transcript says the count was automatic", data["settings"]["requested_speakers"] is None
          and "2 speakers (was 1)" in win.lbl_detect.text(), win.lbl_detect.text())
    check("clips for both speakers", all(data["speakers"][s]["samples"] for s in data["speaker_order"])
          and win.spk_table.rowCount() == 2)
    snap(win, "dashboard-redetected.png")

    print("5. cancelling")
    before = master.read_bytes()
    check("detection starts", win.redetect_speakers({"num_speakers": 1}) is True)
    worker = win._spk_proc.processId()
    wait_until(lambda: monitors(worker), 20000)
    watching = monitors(worker)
    win.cancel_redetect()
    wait_until(lambda: win._spk_proc is None, 20000)
    wait_until(lambda: not watching & monitors(), 5000)
    check("cancelling leaves no GPU monitor running", len(watching) == 1 and not watching & monitors(),
          f"{len(watching)} before, {len(watching & monitors())} after")
    check("cancelled, and the transcript is unchanged", (win.last_redetect or {}).get("cancelled") is True
          and master.read_bytes() == before and "cancelled" in win.lbl_detect.text(), str(win.last_redetect))
    check("the file list and the Progress panel are back as they were", win.table.item(0, 2).text() == "Done"
          and win.table.item(0, 3).text() == "100%" and win.lbl_stage.text() == "Cancelled"
          and win.bar_file.value() == 0 and win.spk_table.isEnabled(), win.lbl_stage.text())
    check("the button is ready again", win.btn_redetect.text() == "Re-detect speakers..." and win.btn_redetect.isEnabled())

    print("6. a recording that has moved")
    doc_path = win.doc["source"]["path"]
    win.doc["source"]["path"] = str(tmp / "moved away.m4a")
    check("refused without touching anything", win.redetect_speakers({"num_speakers": 1}) is False
          and "not found" in (win.last_redetect or {}).get("error", "") and master.read_bytes() == before,
          str(win.last_redetect))
    win.doc["source"]["path"] = doc_path

    print("7. a transcript with corrections made in the editor (editor closed)")
    project = Project.open(master)                         # what opening it in the editor does
    project.set_turn_text(0, "Corrected by hand " + project.turns[0]["text"])
    project.save()
    corrected = [w["word"] for t in project.turns for w in t["words"]]
    saved = project.path.read_bytes()
    dlg = SpeakersDialog(win, 2, data["settings"], in_editor=False, corrections="saved")
    told = dlg.findChildren(type(win.lbl_detect))[0].text()
    check("the choices say what happens to the corrections", "corrections made in the editor" in told
          and "before-redetect" in told, told)
    check("detection starts on the dashboard", win.redetect_speakers({"num_speakers": 1}) is True
          and win._spk_proc is not None and not getattr(win, "_editors", []), str(win.last_redetect))
    wait_until(lambda: win._spk_proc is None, 240000)
    res = win.last_redetect or {}
    data = json.loads(master.read_text(encoding="utf-8"))
    check("the Speakers tab goes from two speakers to one, without the editor opening",
          res.get("ok") is True and win.spk_table.rowCount() == 1 and len(data["speaker_order"]) == 1
          and win.tabs.currentIndex() == 1 and not getattr(win, "_editors", []), str(res))
    again = Project.open(project.path)
    check("the editor's copy has the one speaker too, and its corrections",
          res.get("project") == "saved" and len(again.doc["speaker_order"]) == 1
          and [w["word"] for t in again.turns for w in t["words"]] == corrected, str(res))
    backup = Path(res.get("backup") or "missing")
    check("the editor's copy as it was is kept", backup.name.endswith(".before-redetect.ltproj")
          and backup.is_file() and backup.read_bytes() == saved and backup.name in win.lbl_detect.text(),
          win.lbl_detect.text())

    print("8. the same with the editor open on it")
    editor = win._launch_editor(master)
    editor.setAttribute(Qt.WA_DontShowOnScreen, True)
    editor.audio_out.setVolume(0.0)
    wait(500)
    check("the editor shows the one speaker", len(editor.project.doc["speaker_order"]) == 1)
    check("detection starts on the dashboard", win.redetect_speakers({}) is True and win._spk_proc is not None
          and editor._spk_proc is None)
    wait_until(lambda: win._spk_proc is None, 240000)
    res = win.last_redetect or {}
    data = json.loads(master.read_text(encoding="utf-8"))
    check("both voices are back on the Speakers tab", res.get("ok") is True and res.get("speakers") == 2
          and win.spk_table.rowCount() == 2 and len(data["speaker_order"]) == 2, str(res))
    check("the open editor follows, and can undo it", res.get("project") == "editor"
          and len(editor.project.doc["speaker_order"]) == 2 and editor.project.can_undo() is not None
          and [w["word"] for t in editor.project.turns for w in t["words"]] == corrected
          and "Ctrl+Z" in win.lbl_detect.text(), str(res))
    editor.close()
    wait(300)
    check("the editor's saved copy has both voices", len(Project.open(project.path).doc["speaker_order"]) == 2)
    check("the recording is untouched", sha(AUDIO) == audio_hash)
finally:
    if win is not None:
        win.close()
        wait(300)
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
