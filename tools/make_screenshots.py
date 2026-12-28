"""Take the documentation screenshots from the real application (Windows, NVIDIA GPU, about 90 seconds).

    .venv\\Scripts\\python.exe tools\\make_screenshots.py [--out docs\\screenshots] [--work C:\\TranscriberDemo]

Every picture shows the app's own windows doing real work on the bundled public-domain recording:
the transcripts, timings and GPU readings are whatever this run produced. Nothing is drawn,
composed or retouched. The windows open beyond the edge of the desktop and are captured one at a
time through Windows itself (PrintWindow), so no other window or notification can end up in a picture.

Three recordings are made from tests/data/public domain interview.m4a:
  "Interview demo"           the recording itself
  "Interview demo (looped)"  repeated six times, long enough to photograph while it runs
  "Interview demo (noisy)"   with background noise, so that some words really are doubtful

Your settings, recordings and transcripts are not read or changed. The work folder has a neutral
name because its path is visible in some pictures; it must not exist yet and is deleted at the end.
"""
from __future__ import annotations

import argparse
import ctypes
import difflib
import json
import os
import shutil
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SOURCE = ROOT / "tests" / "data" / "public domain interview.m4a"
DASHBOARD, EDITOR = (1500, 920), (1500, 800)      # just large enough to show everything

parser = argparse.ArgumentParser(description="Take the documentation screenshots.")
parser.add_argument("--out", type=Path, default=ROOT / "docs" / "screenshots")
parser.add_argument("--work", type=Path, default=Path(os.environ.get("SystemDrive", "C:") + "\\") / "TranscriberDemo")
args = parser.parse_args()
if sys.platform != "win32":
    sys.exit("The screenshots are taken on Windows.")
if args.work.exists():
    sys.exit(f"{args.work} already exists. Remove it or pass another folder with --work.")
args.work.mkdir(parents=True)
os.environ["TRANSCRIBER_SETTINGS_FILE"] = str(args.work / "settings.json")      # never the real preferences

from PySide6.QtCore import QEventLoop, Qt, QTimer, QUrl  # noqa: E402
from PySide6.QtGui import QFont, QImage  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QGroupBox, QScrollArea  # noqa: E402

from app import editor as editor_module, gui, theme  # noqa: E402
from app.config import load_settings, save_settings  # noqa: E402

gui.CONFIG_DIR = args.work / "config"       # the window's batch file goes here, not next to the real one


# ---------------------------------------------------------------------------- helpers

def wait(ms: int) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def wait_until(predicate, seconds: float, what: str) -> None:
    end = time.time() + seconds
    while not predicate():
        if time.time() > end:
            raise SystemExit(f"Timed out waiting for: {what}")
        wait(30)


class _Header(ctypes.Structure):
    _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD)]


user32, gdi32, dwmapi = (ctypes.WinDLL(n) for n in ("user32", "gdi32", "dwmapi"))
for fn, result, params in (
        (user32.GetDC, wintypes.HDC, [wintypes.HWND]), (user32.ReleaseDC, ctypes.c_int, [wintypes.HWND, wintypes.HDC]),
        (user32.GetWindowRect, wintypes.BOOL, [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]),
        (user32.SendMessageW, wintypes.LPARAM, [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]),
        (user32.PrintWindow, wintypes.BOOL, [wintypes.HWND, wintypes.HDC, wintypes.UINT]),
        (gdi32.CreateCompatibleDC, wintypes.HDC, [wintypes.HDC]), (gdi32.DeleteDC, wintypes.BOOL, [wintypes.HDC]),
        (gdi32.CreateCompatibleBitmap, wintypes.HBITMAP, [wintypes.HDC, ctypes.c_int, ctypes.c_int]),
        (gdi32.SelectObject, wintypes.HGDIOBJ, [wintypes.HDC, wintypes.HGDIOBJ]),
        (gdi32.DeleteObject, wintypes.BOOL, [wintypes.HGDIOBJ]),
        (gdi32.GetDIBits, ctypes.c_int, [wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT,
                                         ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT]),
        (dwmapi.DwmGetWindowAttribute, ctypes.c_long, [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD])):
    fn.restype, fn.argtypes = result, params


def capture(window, name: str) -> None:
    """Save one top-level window as Windows shows it. The picture is compared with the application's
    own rendering first, so a window that Windows has not finished drawing is never saved."""
    for _attempt in range(5):
        image, own = photograph(window, name), window.grab().toImage()
        top = image.height() - own.height()                       # the title bar is not in `own`
        points = [(x, y) for x in range(3, own.width() - 3, 11) for y in range(3, own.height() - 3, 11)]
        if abs(image.width() - own.width()) <= 2 and top > 0:
            wrong = sum(image.pixelColor(x, y + top).lightness() - own.pixelColor(x, y).lightness() not in range(-60, 61)
                        for x, y in points)
            if wrong <= 0.02 * len(points):
                return save(image, name)
        window.repaint()
        wait(400)
    raise SystemExit(f"{name}: the window was not drawn completely")


def photograph(window, name: str) -> QImage:
    """One top-level window, title bar included, as Windows itself renders it."""
    hwnd = int(window.winId())
    # The neutral title bar, whether or not Windows gave this window the focus: otherwise some pictures
    # would show the user's own accent colour and others would not.
    user32.SendMessageW(hwnd, 0x0086, 0, 0)                        # WM_NCACTIVATE, inactive
    wait(150)
    full, frame = wintypes.RECT(), wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(full))
    if dwmapi.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(frame), ctypes.sizeof(frame)):  # the visible frame
        frame = full
    w, h = full.right - full.left, full.bottom - full.top
    screen = user32.GetDC(None)
    dc, bitmap = gdi32.CreateCompatibleDC(screen), gdi32.CreateCompatibleBitmap(screen, w, h)
    old = gdi32.SelectObject(dc, bitmap)
    drawn = user32.PrintWindow(hwnd, dc, 2)                       # 2: include hardware-rendered content
    gdi32.SelectObject(dc, old)
    header = _Header(ctypes.sizeof(_Header), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
    pixels = ctypes.create_string_buffer(w * h * 4)
    gdi32.GetDIBits(dc, bitmap, 0, h, pixels, ctypes.byref(header), 0)
    gdi32.DeleteObject(bitmap)
    gdi32.DeleteDC(dc)
    user32.ReleaseDC(None, screen)
    if not drawn:
        raise SystemExit(f"Windows could not capture the window for {name}")
    image = QImage(pixels.raw, w, h, w * 4, QImage.Format_RGB32)
    # leave out the one-pixel line Windows draws around the window
    return image.copy(frame.left - full.left + 1, frame.top - full.top + 1, frame.right - frame.left - 2,
                      frame.bottom - frame.top - 2)


def save(image, name: str) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    if not image.save(str(args.out / name), "PNG"):
        raise SystemExit(f"Could not write {name}")
    print(f"  {name}  {image.width()} x {image.height()}", flush=True)


def present(window, size) -> None:
    """Show a window beyond the left edge of the desktop, without taking the keyboard focus. The
    position is set before Windows creates the window: one that starts on a screen with another
    scaling and is moved afterwards is only partly drawn."""
    left = min(s.geometry().left() for s in QApplication.screens())
    window.setAttribute(Qt.WA_ShowWithoutActivating, True)
    window.setGeometry(left - size[0] - 200, 60, *size)
    window.show()
    wait(600)


def open_editor(win, transcript: Path):
    """The editor, opened the way the main window opens it, but placed before it is shown."""
    window = editor_module.open_editor(transcript, gui.QSS, win._theme_changed, win)
    win._editors = [*getattr(win, "_editors", []), window]
    window.audio_out.setVolume(0.0)
    present(window, EDITOR)
    return window


def capture_dialog(open_it, name: str, prepare=None) -> None:
    """Open a modal dialog through the app's own button, photograph it, and cancel it."""
    def shoot() -> None:
        dialog = QApplication.activeModalWidget()
        if not isinstance(dialog, QDialog):
            raise SystemExit(f"The dialog for {name} did not open")
        if prepare:
            prepare(dialog)
        wait(300)
        capture(dialog, name)
        dialog.reject()

    QTimer.singleShot(500, shoot)
    open_it()


def show_end(view) -> None:
    """Scroll past the transcript's header, to the conversation."""
    view.verticalScrollBar().setValue(view.verticalScrollBar().maximum())
    wait(300)


def recording(name: str, *ffmpeg: str) -> Path:
    path = args.work / "Recordings" / f"{name}.m4a"
    path.parent.mkdir(exist_ok=True)
    if ffmpeg:
        subprocess.run(["ffmpeg", "-v", "error", *ffmpeg, str(path)], check=True, creationflags=subprocess.CREATE_NO_WINDOW)
    else:
        shutil.copyfile(SOURCE, path)
    return path


# ---------------------------------------------------------------------------- the tour

def tour() -> None:
    demo = recording("Interview demo")
    looped = recording("Interview demo (looped)", "-stream_loop", "5", "-i", str(SOURCE), "-c", "copy")
    noisy = recording("Interview demo (noisy)", "-i", str(SOURCE), "-filter_complex",
                      "[0:a]volume=0.5[v];anoisesrc=color=pink:amplitude=0.125:seed=7:sample_rate=44100:duration=57.75[n];"
                      "[v][n]amix=inputs=2:duration=first:normalize=0", "-ac", "1", "-c:a", "aac", "-b:a", "64k")

    win = gui.MainWindow()
    present(win, DASHBOARD)
    win.add_paths([demo, looped, noisy])
    first, long, hard = win.jobs
    progress = next(b for b in win.findChildren(QGroupBox) if b.title() == "Progress")
    wait(2500)                              # until the GPU and memory readings have arrived
    capture(win, "dashboard-light.png")

    print("transcribing", flush=True)
    win.start()
    wait_until(lambda: win.current is long and win.stage == "transcribe" and win.stage_pct >= 40, 240, "transcription")
    wait(600)
    capture(win, "transcription-progress.png")
    save(progress.grab().toImage(), "gpu-monitoring.png")
    wait_until(lambda: win.proc is None, 400, "the batch")
    if not all(j.status == "Done" for j in win.jobs):
        raise SystemExit("Not every recording was transcribed: " + str([(j.status, j.error) for j in win.jobs]))
    win.table.selectRow(2)                  # the noisy one is only needed in the editor
    win.remove_selected()

    print("dashboard", flush=True)
    for row, job in enumerate((long, first)[::-1]):
        win.table.selectRow(row)
        win._show_result(job)
        for edit, name in zip(win._name_edits.values(), ("Alex", "Sam")):
            edit.setText(name)
        if job is first:
            win.tabs.setCurrentIndex(1)
            wait(1200)
            capture(win, "speaker-management.png")
        win.apply_names()
        if job is first:
            wait(1200)
            show_end(win.txt_view)
            capture(win, "transcription-complete.png")
            save(win.findChild(QScrollArea).widget().grab().toImage(), "settings.png")
    win.tabs.setCurrentIndex(1)
    capture_dialog(win.btn_redetect.click, "speaker-redetection-dialog.png")
    if not win.redetect_speakers({}):
        raise SystemExit("Speaker detection did not start")
    wait_until(lambda: win._spk_ctx.get("stage") == "diarize" and (win._spk_ctx.get("pct") or 0) >= 50, 90, "speaker detection")
    wait(500)
    capture(win, "speaker-redetection.png")
    wait_until(lambda: win._spk_proc is None, 120, "the new speakers")

    print("editor", flush=True)
    editor = open_editor(win, first.json_path)
    editor.seek(33.0)
    editor.toggle_play()
    wait_until(lambda: editor.position() > 34.9, 20, "playback")
    capture(editor, "editor-playback.png")
    editor.toggle_play()
    capture_dialog(editor.export_dialog, "export-options.png")
    editor.show_find()
    editor.ed_find.setText("house")
    editor.find_next()
    wait(400)
    capture(editor, "editor-light.png")
    editor.findbar.setVisible(False)

    print("corrections", flush=True)
    doubtful = open_editor(win, hard.json_path)
    corrected_at = correct_misheard_word(doubtful, first.json_path)
    wait(3500)                              # typing is committed, then saved
    doubtful.seek(corrected_at + 0.05)
    wait(300)
    capture(doubtful, "editor-confidence.png")

    print("dark theme", flush=True)
    win.table.selectRow(0)
    win.tabs.setCurrentIndex(0)
    win.toggle_theme()
    wait(600)
    show_end(win.txt_view)
    capture(win, "dashboard-dark.png")
    editor.wave.set_selection((44.8, 50.7))
    editor.seek(47.0)
    wait(600)
    capture(editor, "editor-dark.png")
    for window in (doubtful, editor):
        window.close()
        window.player.setSource(QUrl())     # lets go of the recording, so the work folder can be deleted
    win.close()
    wait(500)


def correct_misheard_word(editor, clean: Path) -> float:
    """Fix a word the noise made the recogniser mishear (found by comparing with the transcript of
    the clean recording), with real key presses, the way a person would. Returns when it is spoken."""
    def key(word: str) -> str:
        return word.lower().strip(".,?!")

    heard = [(t, w) for t, turn in enumerate(editor.project.turns) for w in range(len(turn["words"]))]
    words = [editor.project.turns[t]["words"][w]["word"] for t, w in heard]
    truth = [w["word"] for turn in json.loads(clean.read_text(encoding="utf-8"))["turns"] for w in turn["words"]]
    matcher = difflib.SequenceMatcher(None, [key(w) for w in words], [key(w) for w in truth], autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "replace" and i2 - i1 == j2 - j1:
            editor.text.setTextCursor(editor.text.word_cursor(*heard[i1]))
            QTest.keyClicks(editor.text, truth[j1])
            print(f"  corrected: {words[i1]} -> {truth[j1]}")
            turn, word = heard[i1]
            return editor.project.turns[turn]["words"][word]["start"]
    print("  nothing was misheard this time, so nothing was corrected")
    return 0.0


def main() -> int:
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    font = QFont("Segoe UI")
    font.setPointSize(10)
    app.setFont(font)
    settings = load_settings()
    settings.update(output_dir=str(args.work / "Transcripts"), speaker_mode="exact", num_speakers=2, theme="light")
    save_settings(settings)
    theme.apply(app, gui.QSS, "light")
    print(f"Screenshots go to {args.out}")
    try:
        tour()
    finally:
        shutil.rmtree(args.work, ignore_errors=True)
        if args.work.exists():
            print(f"Please delete {args.work}: a file in it is still in use.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
