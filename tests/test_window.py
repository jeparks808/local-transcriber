"""Main window checks that need no GPU and no model: starting, adding files, themes, the Help menu,
whether every setting can be seen, and what happens to files that are missing or damaged (about 15 seconds).

    .venv\\Scripts\\python.exe tests\\test_window.py

The window is real but kept off-screen. Everything is written to a temporary folder; your settings
and transcripts are not touched.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
tmp = Path(tempfile.mkdtemp(prefix="window_test_"))
os.environ["TRANSCRIBER_SETTINGS_FILE"] = str(tmp / "settings.json")    # never the real preferences

from PySide6.QtCore import QEventLoop, QMimeData, QPointF, Qt, QTimer, QUrl  # noqa: E402
from PySide6.QtGui import QColor, QDropEvent, QFont  # noqa: E402
from PySide6.QtWidgets import QApplication, QScrollArea  # noqa: E402

from app import gui, theme  # noqa: E402
from tests.sample import AUDIO, LENGTH, write_transcript  # noqa: E402

gui.CONFIG_DIR = tmp / "config"
passed = failed = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global passed, failed
    passed, failed = passed + bool(condition), failed + (not condition)
    print(f"  {'ok  ' if condition else 'FAIL'}  {name}  {'' if condition else detail}")


def wait(ms: int) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


audio_hash = hashlib.sha256(AUDIO.read_bytes()).hexdigest()
def contrast(a, b) -> float:
    """WCAG contrast ratio of two colours (1 = the same, 3 = the minimum for a control's outline)."""
    def light(c) -> float:
        parts = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in (c.redF(), c.greenF(), c.blueF())]
        return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2]
    hi, lo = sorted((light(a), light(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def seen(widget, x0: float, x1: float, y0: float = 0.0, y1: float = 1.0) -> int:
    """Pixels that stand out in a part of the widget (given as fractions), compared with that part's background."""
    image = widget.grab().toImage()
    xs = range(int(image.width() * x0) + 1, int(image.width() * x1) - 1)
    ys = range(int(image.height() * y0) + 2, int(image.height() * y1) - 2)
    colours = [image.pixelColor(x, y) for x in xs for y in ys]
    background = max(set(c.rgb() for c in colours), key=[c.rgb() for c in colours].count)
    return sum(contrast(c, QColor(background)) >= 3 for c in colours)


def outlined(box) -> bool:
    """Each of the four sides of an empty check box stands out from the middle of the box."""
    image = box.grab().toImage()
    side, middle = 16 * image.devicePixelRatio(), image.height() / 2
    inside = image.pixelColor(int(side / 2), int(middle))

    def edge(x0: float, x1: float, y0: float, y1: float) -> float:
        return max(contrast(image.pixelColor(x, y), inside) for x in range(max(0, int(x0)), int(x1) + 1)
                   for y in range(max(0, int(y0)), min(image.height(), int(y1) + 1)))
    near = 3 * image.devicePixelRatio()
    top, bottom = middle - side / 2, middle + side / 2
    return min(edge(0, near, middle, middle), edge(side - near, side, middle, middle),
               edge(side / 2, side / 2, top - near, top + near), edge(side / 2, side / 2, bottom - near, bottom + near)) >= 3


app = QApplication(sys.argv[:1])
app.setStyle("Fusion")
font = QFont("Segoe UI")                                    # as in app.gui.main: the widths depend on it
font.setPointSize(10)
app.setFont(font)
win = None
try:
    print("1. starting and adding files")
    theme.apply(app, gui.QSS, "light")
    win = gui.MainWindow()
    win.setAttribute(Qt.WA_DontShowOnScreen, True)
    win.show()
    wait(300)
    check("the window starts with nothing to do", win.isVisible() and not win.jobs and not win.btn_start.isEnabled())
    folder = tmp / "recordings"
    folder.mkdir()
    shutil.copyfile(AUDIO, folder / "in a folder.m4a")
    (folder / "notes.txt").write_text("not a recording", encoding="utf-8")
    data = QMimeData()
    data.setUrls([QUrl.fromLocalFile(str(p)) for p in (AUDIO, folder, folder / "notes.txt")])
    win.dropEvent(QDropEvent(QPointF(50, 50), Qt.CopyAction, data, Qt.LeftButton, Qt.NoModifier))
    check("dropping a file and a folder adds the recordings only", [j.path.name for j in win.jobs]
          == [AUDIO.name, "in a folder.m4a"], str([j.path.name for j in win.jobs]))
    check("their length is read", all(abs((j.duration or 0) - LENGTH) < 0.1 for j in win.jobs), str([j.duration for j in win.jobs]))
    check("a file already in the list is not added twice", win.add_paths([AUDIO]) == 0 and len(win.jobs) == 2)
    check("the transcription can be started", win.btn_start.isEnabled())

    print("2. menus and themes")
    opened: list[Path] = []
    win._open_path = opened.append
    guide = next(a for m in win.menuBar().actions() if m.text() == "&Help" for a in m.menu().actions()
                 if a.text() == "User guide")
    guide.trigger()
    check("Help > User guide opens docs/USER_GUIDE.md, which exists",
          opened == [ROOT / "docs" / "USER_GUIDE.md"] and opened[0].is_file(), str(opened))
    win.toggle_theme()
    check("dark theme", app.palette().window().color().lightness() < 60 and win.act_dark.isChecked())
    win.toggle_theme()
    check("and back to light", app.palette().window().color().lightness() > 200 and not win.act_dark.isChecked())

    real, win.gpu_proc, win._gpu_buf = win.gpu_proc, SimpleNamespace(), b""
    for piece in (b"NVIDIA GeForce Test Card", b", 42, 2048, 8192, 5", b"1\r\nNVIDIA Ge"):      # one reading in pieces
        win.gpu_proc.readAllStandardOutput = lambda data=piece: data
        win._on_gpu()
    win.gpu_proc, win._gpu_buf = real, b""
    check("a GPU reading that arrives in pieces is put together", win.lbl_gpu.text() == "Test Card  51\N{DEGREE SIGN}C"
          and win.bar_util.value() == 42 and "2.0 / 8.0 GB" in win.bar_vram.format(), win.lbl_gpu.text())

    print("3. every setting can be seen")
    win.chk_verbatim.setChecked(False)
    for name in ("light", "dark"):
        theme.apply(app, gui.QSS, name)
        wait(50)
        check(f"{name}: an empty check box has a visible outline", outlined(win.chk_verbatim))
        spin, edge = win.sp_batch, 1 - 20 / win.sp_batch.width()
        up, down = seen(spin, edge, 1.0, 0.1, 0.5), seen(spin, edge, 1.0, 0.5, 0.9)
        check(f"{name}: number boxes have an arrow up and an arrow down", min(up, down) >= 4 and max(up, down) <= 2 * min(up, down),
              f"{up} and {down} pixels")
    theme.apply(app, gui.QSS, "light")
    win.resize(1220, 640)                                   # too low for all the settings: the scroll bar appears
    wait(200)
    area = next(a for a in win.findChildren(QScrollArea) if a.isAncestorOf(win.cmb_model))
    view = area.viewport()
    hidden = [w.objectName() or type(w).__name__ for w in (win.cmb_model, win.cmb_lang, win.ed_vocab, win.cmb_spk,
              win.cmb_preset, win.cmb_device, win.cmb_compute, win.sp_batch, win.sp_beam, win.ed_out)
              if w.mapTo(view, w.rect().topRight()).x() >= view.width()]
    check("the scroll bar does not cover the settings", area.verticalScrollBar().isVisible() and not hidden, str(hidden))

    print("4. opening a transcript")
    master = write_transcript(tmp / "transcript")
    job = gui.Job(AUDIO)
    job.status, job.json_path, job.out_dir = "Done", master, master.parent
    win.jobs = [job]
    win._refresh_table()
    win._show_result(job)
    check("text and speakers are shown", "country house" in win.txt_view.toPlainText() and win.spk_table.rowCount() == 2)
    broken = gui.Job(AUDIO)
    broken.json_path = tmp / "damaged.json"
    broken.json_path.write_text("{ not json", encoding="utf-8")
    win._show_result(broken)
    check("a damaged transcript is reported and the one on screen stays", win.doc_job is job
          and "Could not open" in win.log_view.toPlainText())

    print("5. recordings that are missing or damaged")
    gone = folder / "in a folder.m4a"
    win.jobs = []
    win.add_paths([gone])
    gone.unlink()
    win.start()
    check("a recording that has disappeared fails with a reason", win.jobs[0].status == "Failed"
          and "no longer exists" in win.jobs[0].error and win.proc is None, str(win.jobs[0].error))
    bad = folder / "damaged.m4a"
    bad.write_bytes(b"this is not audio" * 100)
    job_file = tmp / "job.json"
    job_file.write_text(json.dumps({"input_path": str(bad), "output_dir": str(tmp / "out"), "device": "cpu",
                                    "compute_type": "int8", "diarize": False}), encoding="utf-8")
    p = subprocess.run([sys.executable, "-m", "app.runner", str(job_file)], cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    events = [json.loads(line[8:]) for line in p.stdout.splitlines() if line.startswith("@@EVENT ")]
    error = next((e["error"] for e in events if e["event"] == "error"), "")
    check("a damaged recording gives a plain explanation, not a crash", p.returncode == 1
          and error.startswith("FFmpeg could not decode 'damaged.m4a'"), error[:300] or p.stderr[-500:])
    settings = tmp / "settings.json"
    settings.write_text("{ not json", encoding="utf-8")
    check("damaged settings fall back to the defaults", gui.load_settings()["model"] == "large-v3")
    check("the bundled recording is unchanged", hashlib.sha256(AUDIO.read_bytes()).hexdigest() == audio_hash)
finally:
    if win is not None:
        win.close()
        wait(300)
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
