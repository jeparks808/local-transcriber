"""Interactive transcript editor: waveform, synchronized playback, corrections, speakers.

The editor works on a Project (see project.py). The recording is only ever played and read;
corrections are autosaved to the project file. Re-transcribing a selection runs in the same
separate worker process the dashboard uses, so the window never freezes.
"""
from __future__ import annotations

import bisect
import json
import tempfile
import time
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QPointF, QProcess, QProcessEnvironment, QRectF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QAction, QColor, QFont, QIcon, QKeySequence, QPainter, QPen, QPixmap, QTextBlockFormat, QTextCharFormat,
    QTextCursor,
)
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox, QPushButton, QSpinBox, QSplitter,
    QTableWidget, QTableWidgetItem, QTextEdit, QToolButton, QVBoxLayout, QWidget,
)

from . import theme
from .config import APP_NAME, MEDIA_EXTENSIONS, MODEL_CHOICES, ROOT, JobConfig, load_settings, save_settings
from .postprocess import low_alignment
from .project import cut_clip, detection_mode, Project, ProjectError, waveform_peaks

LOW_ALIGN_SCORE = 0.20       # wav2vec2 could not place the word confidently
LOW_ASR_LOGPROB = -1.0       # Whisper itself was unsure of the whole chunk
SPEEDS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
EXPORT_LABELS = {"txt": "Plain text (.txt)", "md": "Markdown (.md)", "docx": "Word (.docx)",
                 "srt": "Subtitles (.srt)", "json": "JSON with word times (.json)"}


def clock(seconds: float, tenths: bool = False) -> str:
    seconds = max(0.0, float(seconds))
    h, m, s = int(seconds) // 3600, int(seconds) % 3600 // 60, seconds % 60
    body = f"{m:02d}:{s:04.1f}" if tenths else f"{m:02d}:{int(s):02d}"
    return f"{h}:{body}" if h else body


# ============================================================================ waveform

class WaveformView(QWidget):
    seekRequested = Signal(float)
    selectionChanged = Signal(float, float)        # (-1, -1) when cleared

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(110)
        self.setMouseTracking(True)
        self.peaks = None
        self.rate = 200
        self.duration = 0.0
        self.position = 0.0
        self.view_start = 0.0
        self.px_per_sec = 20.0
        self.selection: Optional[tuple[float, float]] = None
        self.bands: list[tuple[float, float, QColor]] = []     # who is speaking when
        self.theme_name = "light"
        self.follow = True
        self._cache: Optional[QPixmap] = None
        self._cache_key = None
        self._press_x: Optional[float] = None
        self._dragging = False

    # ---- data

    def set_audio(self, peaks, duration: float) -> None:
        self.peaks, self.duration = peaks, max(duration, 0.01)
        self.fit()

    def set_bands(self, bands) -> None:
        self.bands = bands
        self._cache = None
        self.update()

    def set_theme(self, name: str) -> None:
        self.theme_name = name
        self._cache = None
        self.update()

    def fit(self) -> None:
        self.px_per_sec = max(self.width(), 200) / max(self.duration, 0.01)
        self.view_start = 0.0
        self._cache = None
        self.update()

    def zoom(self, factor: float, anchor_x: Optional[float] = None) -> None:
        anchor_x = self.width() / 2 if anchor_x is None else anchor_x
        t = self.x_to_time(anchor_x)
        lowest = self.width() / max(self.duration, 0.01)
        self.px_per_sec = min(max(self.px_per_sec * factor, lowest), 600.0)
        self.view_start = t - anchor_x / self.px_per_sec
        self._clamp()

    def _clamp(self) -> None:
        span = self.width() / self.px_per_sec
        self.view_start = min(max(0.0, self.view_start), max(0.0, self.duration - span))
        self._cache = None
        self.update()

    def x_to_time(self, x: float) -> float:
        return min(max(self.view_start + x / self.px_per_sec, 0.0), self.duration)

    def time_to_x(self, t: float) -> float:
        return (t - self.view_start) * self.px_per_sec

    def set_position(self, t: float) -> None:
        self.position = t
        if self.follow and self._press_x is None:
            span = self.width() / self.px_per_sec
            if t < self.view_start or t > self.view_start + span * 0.95:
                self.view_start = t - span * 0.1
                self._clamp()
                return
        self.update()

    def set_selection(self, sel: Optional[tuple[float, float]]) -> None:
        self.selection = sel
        self.selectionChanged.emit(*(sel or (-1.0, -1.0)))
        self.update()

    # ---- painting

    def _render(self) -> QPixmap:
        dark = theme.is_dark(self.theme_name)
        w, h = max(self.width(), 1), max(self.height(), 1)
        scale = self.devicePixelRatioF()        # draw in real screen pixels, or 125% scaling blurs it
        pix = QPixmap(round(w * scale), round(h * scale))
        pix.setDevicePixelRatio(scale)
        pix.fill(QColor("#1b1e24" if dark else "#fbfcfe"))
        p = QPainter(pix)
        ruler_h, band_h = 16, 6
        top, bottom = ruler_h + band_h + 2, h - 2
        mid, half = (top + bottom) / 2, (bottom - top) / 2
        # speaker bands
        for start, end, colour in self.bands:
            x0, x1 = self.time_to_x(start), self.time_to_x(end)
            if x1 >= 0 and x0 <= w:
                p.fillRect(QRectF(max(x0, 0), ruler_h, max(min(x1, w) - max(x0, 0), 1), band_h), colour)
        # waveform
        if self.peaks is not None and len(self.peaks):
            import numpy as np

            columns = pix.width()
            edges = ((self.view_start + np.arange(columns + 1) / scale / self.px_per_sec) * self.rate).astype(np.int64)
            edges = np.clip(edges, 0, len(self.peaks))
            p.setPen(QPen(QColor("#7aa7ff" if dark else "#5b7fd6"), 1 / scale))
            lows, highs = self.peaks[:, 0], self.peaks[:, 1]
            for column in range(columns):
                a, b = int(edges[column]), int(edges[column + 1])
                if a >= len(self.peaks):
                    break
                b = max(b, a + 1)
                lo, hi = float(lows[a:b].min()), float(highs[a:b].max())
                x = (column + 0.5) / scale
                p.drawLine(QPointF(x, mid - hi * half), QPointF(x, mid - lo * half + 1))
        # time ruler
        span = w / self.px_per_sec
        step = next((s for s in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600) if s * self.px_per_sec >= 70), 600)
        p.setPen(QColor("#9299a6" if dark else "#666c78"))
        f = QFont(self.font())
        f.setPointSize(8)
        p.setFont(f)
        t = int(self.view_start // step) * step
        while t <= self.view_start + span:
            x = self.time_to_x(t)
            if x >= 0:
                p.drawLine(QPointF(x, 0), QPointF(x, ruler_h - 4))
                p.drawText(QPointF(x + 3, ruler_h - 5), clock(t))
            t += step
        p.end()
        return pix

    def paintEvent(self, _event):  # noqa: N802
        key = (self.width(), self.height(), round(self.view_start, 4), round(self.px_per_sec, 4), self.theme_name,
               self.devicePixelRatioF())
        if self._cache is None or self._cache_key != key:
            self._cache, self._cache_key = self._render(), key
        p = QPainter(self)
        p.drawPixmap(0, 0, self._cache)
        if self.selection:
            x0, x1 = self.time_to_x(self.selection[0]), self.time_to_x(self.selection[1])
            p.fillRect(QRectF(x0, 0, x1 - x0, self.height()), QColor(47, 111, 237, 60))
        x = self.time_to_x(self.position)
        p.setPen(QPen(QColor("#ff5a4f"), 2))
        p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
        p.end()

    def resizeEvent(self, event):  # noqa: N802
        if self.duration and self.px_per_sec * self.duration < self.width():
            self.fit()
        self._cache = None
        super().resizeEvent(event)

    # ---- mouse

    def mousePressEvent(self, event):  # noqa: N802
        if event.button() == Qt.LeftButton:
            self._press_x, self._dragging = event.position().x(), False

    def mouseMoveEvent(self, event):  # noqa: N802
        if self._press_x is not None and abs(event.position().x() - self._press_x) > 4:
            self._dragging = True
            a, b = sorted((self.x_to_time(self._press_x), self.x_to_time(event.position().x())))
            self.selection = (a, b)
            self.update()

    def mouseReleaseEvent(self, event):  # noqa: N802
        if event.button() != Qt.LeftButton or self._press_x is None:
            return
        if self._dragging and self.selection and self.selection[1] - self.selection[0] >= 0.2:
            self.set_selection(self.selection)
        else:
            self.set_selection(None)
            self.seekRequested.emit(self.x_to_time(event.position().x()))
        self._press_x, self._dragging = None, False

    def wheelEvent(self, event):  # noqa: N802
        delta = event.angleDelta().y()
        if event.modifiers() & Qt.ShiftModifier:
            self.view_start -= delta / 120 * (self.width() / self.px_per_sec) * 0.15
            self._clamp()
        elif delta:
            self.zoom(1.25 if delta > 0 else 0.8, event.position().x())


# ============================================================================ transcript

class TranscriptEdit(QTextEdit):
    """Every turn is two text blocks: a header (speaker, time) and an editable body."""

    wordClicked = Signal(int, int)          # turn, word
    edited = Signal()                       # the project changed
    undoRequested = Signal()
    redoRequested = Signal()
    menuRequested = Signal(object, int, int)   # global pos, turn, word

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("transcript")
        self.setUndoRedoEnabled(False)       # the project keeps the history
        self.setAcceptRichText(False)
        self.project: Optional[Project] = None
        self.theme_name = "light"
        self.offsets: list[list[tuple[int, int]]] = []
        self._building = False
        self._pending: Optional[int] = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(700)
        self._timer.timeout.connect(self.commit)
        self.textChanged.connect(self._on_text_changed)
        f = QFont("Segoe UI")
        f.setPointSize(11)
        self.setFont(f)

    # ---- building

    def _colour(self, label: Optional[str]) -> QColor:
        order = self.project.doc.get("speaker_order", []) if self.project else []
        if label in order:
            return theme.speaker_colour(order.index(label), self.theme_name)
        return QColor("#9299a6")

    def _word_format(self, word: dict) -> QTextCharFormat:
        fmt = QTextCharFormat()
        dark = theme.is_dark(self.theme_name)
        score, logprob = word.get("score"), word.get("logprob")
        tips = []
        if logprob is not None and logprob < LOW_ASR_LOGPROB:
            fmt.setUnderlineStyle(QTextCharFormat.WaveUnderline)
            fmt.setUnderlineColor(QColor("#ff6b6b" if dark else "#d92d20"))
            tips.append(f"recognition confidence low (log-probability {logprob:.2f})")
        elif low_alignment(word["word"], score):
            fmt.setUnderlineStyle(QTextCharFormat.DotLine)
            fmt.setUnderlineColor(QColor("#f0b35a" if dark else "#c27803"))
            tips.append(f"timing confidence low (alignment score {score:.2f})")
        if word.get("edited"):
            tips.append("corrected by hand")
        if word.get("redone"):
            tips.append("re-transcribed")
        if tips:
            fmt.setToolTip(f"{word['word']}: " + "; ".join(tips))
        return fmt

    def _insert_words(self, cursor: QTextCursor, words: list[dict]) -> list[tuple[int, int]]:
        offs, pos = [], 0
        plain = QTextCharFormat()
        for k, w in enumerate(words):
            if k:
                cursor.insertText(" ", plain)
                pos += 1
            cursor.insertText(w["word"], self._word_format(w))
            offs.append((pos, pos + len(w["word"])))
            pos += len(w["word"])
        return offs

    def _header_text(self, cursor: QTextCursor, index: int) -> None:
        turn = self.project.turns[index]
        name_fmt = QTextCharFormat()
        name_fmt.setFontWeight(QFont.Bold)
        name_fmt.setForeground(self._colour(turn.get("speaker")))
        meta = QTextCharFormat()
        meta.setForeground(QColor("#9299a6" if theme.is_dark(self.theme_name) else "#7a808c"))
        meta.setFontPointSize(8.5)
        cursor.insertText(self.project.speaker_label(turn.get("speaker")) or "Unknown speaker", name_fmt)
        extra = "   " + clock(turn["start"])
        if turn.get("overlaps_previous"):
            extra += "   (overlapping)"
        for note in turn.get("notes", []):
            length = max(note["end"] - note["start"], 0)
            who = self.project.speaker_label(note.get("speaker"))
            extra += f"   [{note['kind']}" + (f" - {who}" if note["kind"] == "crosstalk" else "") + f" {length:.0f}s]"
        cursor.insertText(extra, meta)

    def rebuild(self) -> None:
        self._timer.stop()
        self._pending = None
        scroll = self.verticalScrollBar().value()
        self._building = True
        self.clear()
        self.offsets = []
        cursor = QTextCursor(self.document())
        head, body = QTextBlockFormat(), QTextBlockFormat()
        head.setTopMargin(12)
        body.setBottomMargin(2)
        body.setLineHeight(125, 1)        # proportional
        for i, turn in enumerate(self.project.turns if self.project else []):
            if i:
                cursor.insertBlock(head)
            else:
                cursor.setBlockFormat(head)
            self._header_text(cursor, i)
            cursor.insertBlock(body)
            self.offsets.append(self._insert_words(cursor, turn["words"]))
        self._building = False
        self.verticalScrollBar().setValue(scroll)

    def refresh_turn(self, index: int) -> None:
        """Rewrite one turn's two blocks from the model, keeping the caret where it was."""
        doc = self.document()
        caret = self.textCursor()
        in_block = caret.block().blockNumber() == index * 2 + 1
        rel = caret.positionInBlock()
        self._building = True
        for number, body in ((index * 2, False), (index * 2 + 1, True)):
            cursor = QTextCursor(doc.findBlockByNumber(number))
            cursor.movePosition(QTextCursor.EndOfBlock, QTextCursor.KeepAnchor)
            cursor.removeSelectedText()
            if body:
                self.offsets[index] = self._insert_words(cursor, self.project.turns[index]["words"])
            else:
                self._header_text(cursor, index)
        self._building = False
        if in_block:
            block = doc.findBlockByNumber(index * 2 + 1)
            caret = QTextCursor(block)
            caret.setPosition(block.position() + min(rel, block.length() - 1))
            self.setTextCursor(caret)

    # ---- lookups

    def locate(self, position: int) -> tuple[int, int]:
        """(turn, word) for a document position; word is -1 on a header."""
        block = self.document().findBlock(position)
        turn = block.blockNumber() // 2
        if turn >= len(self.offsets):
            return -1, -1
        if block.blockNumber() % 2 == 0 or not self.offsets[turn]:
            return turn, -1
        rel = position - block.position()
        starts = [a for a, _ in self.offsets[turn]]
        return turn, max(0, bisect.bisect_right(starts, rel) - 1)

    def word_cursor(self, turn: int, word: int) -> Optional[QTextCursor]:
        if not (0 <= turn < len(self.offsets)) or not (0 <= word < len(self.offsets[turn])):
            return None
        block = self.document().findBlockByNumber(turn * 2 + 1)
        a, b = self.offsets[turn][word]
        cursor = QTextCursor(block)
        cursor.setPosition(block.position() + a)
        cursor.setPosition(block.position() + b, QTextCursor.KeepAnchor)
        return cursor

    def highlight(self, turn: int, word: int, scroll: bool) -> None:
        cursor = self.word_cursor(turn, word)
        if cursor is None:
            self.setExtraSelections([])
            return
        sel = QTextEdit.ExtraSelection()
        sel.cursor = cursor
        dark = theme.is_dark(self.theme_name)
        sel.format.setBackground(QColor("#b8860b" if dark else "#ffe08a"))
        sel.format.setForeground(QColor("#ffffff" if dark else "#1f232b"))
        self.setExtraSelections([sel])
        if scroll:
            rect = self.cursorRect(cursor)
            view = self.viewport().height()
            if rect.top() < 30 or rect.bottom() > view - 60:
                bar = self.verticalScrollBar()
                bar.setValue(bar.value() + rect.top() - view // 3)

    # ---- editing

    def _on_text_changed(self) -> None:
        if self._building or self.project is None:
            return
        turn, word = self.locate(self.textCursor().position())
        if turn >= 0:
            if self._pending is not None and self._pending != turn:
                self.commit()
            self._pending = turn
            self._timer.start()

    def commit(self) -> None:
        """Push the text typed into the current turn into the project."""
        self._timer.stop()
        index, self._pending = self._pending, None
        if index is None or self.project is None or index >= len(self.project.turns):
            return
        text = self.document().findBlockByNumber(index * 2 + 1).text()
        count = len(self.project.turns)
        if self.project.set_turn_text(index, text):
            if len(self.project.turns) != count:
                self.rebuild()
            else:
                self.refresh_turn(index)
            self.edited.emit()

    def _editable_here(self) -> bool:
        c = self.textCursor()
        doc = self.document()
        a, b = doc.findBlock(c.selectionStart()), doc.findBlock(c.selectionEnd())
        return a == b and a.blockNumber() % 2 == 1

    def keyPressEvent(self, event):  # noqa: N802
        if event.matches(QKeySequence.Undo):
            self.undoRequested.emit()
            return
        if event.matches(QKeySequence.Redo):
            self.redoRequested.emit()
            return
        key, c = event.key(), self.textCursor()
        pasting = event.matches(QKeySequence.Paste) or event.matches(QKeySequence.Cut)
        modifies = pasting or key in (Qt.Key_Backspace, Qt.Key_Delete, Qt.Key_Return, Qt.Key_Enter) or (
            bool(event.text()) and event.text().isprintable() and not (event.modifiers() & (Qt.ControlModifier | Qt.AltModifier)))
        if not modifies:
            super().keyPressEvent(event)
            return
        if not self._editable_here():
            QApplication.beep()        # speaker lines are changed in the Speakers panel / right-click
            return
        if key in (Qt.Key_Return, Qt.Key_Enter):
            turn, word = self.locate(c.position())
            self.commit()
            rel = c.position() - c.block().position()
            split_at = sum(1 for a, _ in self.offsets[turn] if a < rel) if turn >= 0 else 0
            if self.project.split_turn(turn, split_at):
                self.rebuild()
                self.edited.emit()
            return
        if not c.hasSelection():
            if key == Qt.Key_Backspace and c.positionInBlock() == 0:
                return
            if key == Qt.Key_Delete and c.atBlockEnd():
                return
        super().keyPressEvent(event)

    def insertFromMimeData(self, source):  # noqa: N802
        if self._editable_here() and source.hasText():
            self.textCursor().insertText(" ".join(source.text().split()))

    def mouseReleaseEvent(self, event):  # noqa: N802
        super().mouseReleaseEvent(event)
        if event.button() == Qt.LeftButton and not self.textCursor().hasSelection():
            turn, word = self.locate(self.cursorForPosition(event.position().toPoint()).position())
            if turn >= 0:
                self.wordClicked.emit(turn, max(word, 0))

    def contextMenuEvent(self, event):  # noqa: N802
        turn, word = self.locate(self.cursorForPosition(event.pos()).position())
        if turn >= 0:
            self.menuRequested.emit(event.globalPos(), turn, word)


# ============================================================================ dialogs

class RedoDialog(QDialog):
    def __init__(self, parent, start: float, end: float, settings: dict):
        super().__init__(parent)
        self.setWindowTitle("Re-transcribe selection")
        form = QFormLayout(self)
        form.addRow(QLabel(f"Audio from {clock(start, True)} to {clock(end, True)} ({end - start:.1f} s) will be "
                           "transcribed again, on this computer, and its words replaced.\nYou can undo it."))
        self.model = QComboBox()
        for name, desc in MODEL_CHOICES.items():
            self.model.addItem(f"{name}  -  {desc}", name)
        self.model.setCurrentIndex(max(0, self.model.findData(settings.get("model", "large-v3"))))
        self.beam = QSpinBox()
        self.beam.setRange(1, 10)
        self.beam.setValue(max(5, int(settings.get("beam_size", 5))))
        self.hint = QLineEdit()
        self.hint.setPlaceholderText("Optional: names or terms heard in this passage")
        form.addRow("Model", self.model)
        form.addRow("Beam size", self.beam)
        form.addRow("Hint", self.hint)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Re-transcribe")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)


class SpeakersDialog(QDialog):
    """How many people to look for when detecting speakers again. `last` is the transcript's
    `settings`: the dialog opens on the other choice (automatic <-> a number you set), because
    it is opened to change how the speakers were found. `in_editor` picks the wording;
    `corrections` (dashboard only) says the transcript also has an editor project: "open" when
    that editor is open now, "saved" when it is closed."""

    def __init__(self, parent, current: int, last: Optional[dict] = None, in_editor: bool = True,
                 corrections: str = ""):
        super().__init__(parent)
        self.setWindowTitle("Re-detect speakers")
        form = QFormLayout(self)
        was, how = detection_mode(last)
        now = (f"This transcript has {current} speaker{'s' if current != 1 else ''} now"
               + (f" ({how})" if how else "") + ". ") if current else "This transcript has no speaker labels yet. "
        if in_editor:
            intro = QLabel("Listens to the whole recording again and decides who said each word. "
                           "The text and your corrections are kept; only the speakers change.\n"
                           + now + "Names are kept for voices that match. You can undo it (Ctrl+Z).")
        else:
            intro = QLabel("Listens to the whole recording again and decides who said each word. "
                           "Nothing is transcribed again: the text stays as it is and only the speakers change.\n"
                           + now + "Names are kept for voices that match. The transcript files and the "
                           "speaker clips are rewritten."
                           + ("\n\nThis transcript also has corrections made in the editor. They get the same "
                              "new speakers: the corrected text is kept, and speakers you changed by hand are "
                              "detected afresh. " + (
                                  "In the editor, Ctrl+Z brings the previous speakers back."
                                  if corrections == "open" else
                                  "The editor's copy as it is now is kept as a \"before-redetect\" project file.")
                              if corrections else ""))
        intro.setWordWrap(True)
        form.addRow(intro)
        self.mode = QComboBox()
        self.mode.addItem("Detect automatically", "auto")
        self.mode.addItem("Exact number", "exact")
        self.mode.addItem("Between min and max", "range")
        self.num = QSpinBox()
        self.num.setRange(1, 20)
        self.num.setValue(max(1, current))
        self.min = QSpinBox()
        self.min.setRange(1, 20)
        self.min.setValue(1)
        self.max = QSpinBox()
        self.max.setRange(1, 20)
        self.max.setValue(max(2, current + 1))
        form.addRow("Count", self.mode)
        form.addRow("Speakers", self.num)
        form.addRow("Min", self.min)
        form.addRow("Max", self.max)
        self._form = form
        self.mode.currentIndexChanged.connect(self._sync)
        # opened to change the outcome: offer the other way of counting than the one used last
        self.mode.setCurrentIndex(0 if (was in ("exact", "range") or not current) else 1)
        self._sync()
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Re-detect")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _sync(self) -> None:
        mode = self.mode.currentData()
        self._form.setRowVisible(self.num, mode == "exact")
        self._form.setRowVisible(self.min, mode == "range")
        self._form.setRowVisible(self.max, mode == "range")

    def options(self) -> dict:
        mode = self.mode.currentData()
        lo, hi = sorted((self.min.value(), self.max.value()))
        return {"num_speakers": self.num.value() if mode == "exact" else None,
                "min_speakers": lo if mode == "range" else None,
                "max_speakers": hi if mode == "range" else None}


class ExportDialog(QDialog):
    def __init__(self, parent, folder: Path, chosen: list[str]):
        super().__init__(parent)
        self.setWindowTitle("Export corrected transcript")
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Save the exported files in this folder:"))
        row = QHBoxLayout()
        self.ed_folder = QLineEdit(str(folder))
        self.ed_folder.setMinimumWidth(420)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        row.addWidget(self.ed_folder, 1)
        row.addWidget(browse)
        lay.addLayout(row)
        lay.addWidget(QLabel("Formats:"))
        self.checks = {}
        for fmt, label in EXPORT_LABELS.items():
            c = QCheckBox(label)
            c.setChecked(fmt in chosen)
            self.checks[fmt] = c
            lay.addWidget(c)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Export")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def _browse(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Choose where to save the exported files", self.ed_folder.text())
        if chosen:
            self.ed_folder.setText(str(Path(chosen)))

    def folder(self) -> Path:
        return Path(self.ed_folder.text().strip() or ".")

    def formats(self) -> list[str]:
        return [f for f, c in self.checks.items() if c.isChecked()]


# ============================================================================ window

class EditorWindow(QMainWindow):
    def __init__(self, project: Project, base_qss: str = "", on_theme=None):
        super().__init__()
        self.project = project
        self.settings = load_settings()
        self.theme_name = self.settings.get("theme", "light")
        self._base_qss = base_qss
        self._on_theme = on_theme
        self._starts: list[float] = []
        self._refs: list[tuple[int, int]] = []
        self._current = (-1, -1)
        self._redo_proc: Optional[QProcess] = None
        self._redo_ctx: dict = {}
        self._redo_buf = b""
        self.last_redo: Optional[dict] = None      # outcome of the last re-transcription (tests read it)
        self._spk_proc: Optional[QProcess] = None
        self._spk_ctx: dict = {}
        self._spk_buf = b""
        self.last_redetect: Optional[dict] = None  # outcome of the last speaker re-detection (tests read it)

        self.setWindowTitle(f"{project.doc.get('title', project.path.stem)} - {APP_NAME} Editor")
        icon = ROOT / "app" / "assets" / "icon.ico"
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))
        self.resize(1320, 860)

        self.player = QMediaPlayer(self)
        self.audio_out = QAudioOutput(self)
        self.player.setAudioOutput(self.audio_out)
        self.player.playbackStateChanged.connect(self._on_state)
        self.player.errorOccurred.connect(lambda _e, text: self.statusBar().showMessage("Playback problem: " + text, 8000))

        self._build_ui()
        self._build_toolbar()
        self._load_project()

        self.tick = QTimer(self)
        self.tick.setInterval(33)
        self.tick.timeout.connect(self._on_tick)
        self.tick.start()
        self.autosave = QTimer(self)
        self.autosave.setInterval(2000)
        self.autosave.timeout.connect(self._autosave)
        self.autosave.start()

    # ------------------------------------------------------------------ construction

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("central")
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(10, 8, 10, 6)

        self.wave = WaveformView()
        self.wave.set_theme(self.theme_name)
        self.wave.seekRequested.connect(self.seek)
        self.wave.selectionChanged.connect(self._on_selection)
        outer.addWidget(self.wave)

        row = QHBoxLayout()
        self.btn_back = QPushButton("-5 s")
        self.btn_back.clicked.connect(lambda: self.seek(self.position() - 5))
        self.btn_play = QPushButton("Play")
        self.btn_play.setObjectName("primary")
        self.btn_play.clicked.connect(self.toggle_play)
        self.btn_fwd = QPushButton("+5 s")
        self.btn_fwd.clicked.connect(lambda: self.seek(self.position() + 5))
        self.cmb_speed = QComboBox()
        for s in SPEEDS:
            self.cmb_speed.addItem(f"{s:g}x", s)
        self.cmb_speed.setCurrentIndex(SPEEDS.index(1.0))
        self.cmb_speed.currentIndexChanged.connect(lambda: self.player.setPlaybackRate(float(self.cmb_speed.currentData())))
        self.lbl_time = QLabel("00:00.0 / 00:00")
        self.chk_follow = QCheckBox("Follow playback")
        self.chk_follow.setChecked(True)
        self.chk_follow.toggled.connect(lambda on: setattr(self.wave, "follow", on))
        self.btn_zoom_in, self.btn_zoom_out, self.btn_fit = QPushButton("Zoom +"), QPushButton("Zoom -"), QPushButton("Fit")
        self.btn_zoom_in.clicked.connect(lambda: self.wave.zoom(1.6))
        self.btn_zoom_out.clicked.connect(lambda: self.wave.zoom(0.625))
        self.btn_fit.clicked.connect(self.wave.fit)
        self.lbl_sel = QLabel("Drag on the waveform to select a passage")
        self.lbl_sel.setObjectName("muted")
        self.btn_redo_sel = QPushButton("Re-transcribe selection...")
        self.btn_redo_sel.setEnabled(False)
        self.btn_redo_sel.clicked.connect(self.retranscribe_selection)
        for w in (self.btn_back, self.btn_play, self.btn_fwd, QLabel("Speed"), self.cmb_speed, self.lbl_time,
                  self.chk_follow, self.btn_zoom_out, self.btn_zoom_in, self.btn_fit):
            row.addWidget(w)
        row.addStretch(1)
        row.addWidget(self.lbl_sel)
        row.addWidget(self.btn_redo_sel)
        outer.addLayout(row)

        # find / replace bar
        self.findbar = QWidget()
        self.findbar.setObjectName("findbar")
        fr = QHBoxLayout(self.findbar)
        fr.setContentsMargins(8, 5, 8, 5)
        self.ed_find, self.ed_replace = QLineEdit(), QLineEdit()
        self.ed_find.setPlaceholderText("Find")
        self.ed_replace.setPlaceholderText("Replace with")
        self.chk_case, self.chk_word = QCheckBox("Match case"), QCheckBox("Whole word")
        b_next, b_prev = QPushButton("Next"), QPushButton("Previous")
        b_rep, b_all, b_close = QPushButton("Replace"), QPushButton("Replace all"), QPushButton("Close")
        self.lbl_find = QLabel("")
        self.lbl_find.setObjectName("muted")
        b_next.clicked.connect(lambda: self.find_next(False))
        b_prev.clicked.connect(lambda: self.find_next(True))
        self.ed_find.returnPressed.connect(lambda: self.find_next(False))
        b_rep.clicked.connect(self.replace_one)
        b_all.clicked.connect(self.replace_all)
        b_close.clicked.connect(lambda: self.findbar.setVisible(False))
        for w in (self.ed_find, b_prev, b_next, self.ed_replace, b_rep, b_all, self.chk_case, self.chk_word,
                  self.lbl_find, b_close):
            fr.addWidget(w)
        self.findbar.setVisible(False)
        outer.addWidget(self.findbar)

        split = QSplitter(Qt.Horizontal)
        self.text = TranscriptEdit()
        self.text.theme_name = self.theme_name
        self.text.wordClicked.connect(self._on_word_clicked)
        self.text.edited.connect(self._after_edit)
        self.text.undoRequested.connect(self.undo)
        self.text.redoRequested.connect(self.redo)
        self.text.menuRequested.connect(self._turn_menu)
        split.addWidget(self.text)

        side = QWidget()
        sv = QVBoxLayout(side)
        sv.setContentsMargins(8, 0, 0, 0)
        sv.addWidget(QLabel("<b>Speakers</b>"))
        self.spk = QTableWidget(0, 4)
        self.spk.setHorizontalHeaderLabels(["", "Name", "Words", ""])
        self.spk.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        for col in (0, 2, 3):
            self.spk.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self.spk.verticalHeader().setVisible(False)
        self.spk.setSelectionMode(QTableWidget.NoSelection)
        sv.addWidget(self.spk)
        b_add = QPushButton("Add speaker")
        b_add.clicked.connect(self.add_speaker)
        sv.addWidget(b_add)
        self.btn_redetect = QPushButton("Re-detect speakers...")
        self.btn_redetect.setToolTip("Detect the speakers again, automatically or with a number you choose. "
                                     "The text and corrections are kept.")
        self.btn_redetect.clicked.connect(lambda: self.redetect_speakers())
        sv.addWidget(self.btn_redetect)
        tip = QLabel("Rename: type in the Name box.\nMerge: use the Merge button on a row.\n"
                     "Reassign a turn: right-click it in the transcript.\n"
                     "Wrong number of speakers: Re-detect speakers.")
        tip.setObjectName("muted")
        tip.setWordWrap(True)
        sv.addWidget(tip)
        sv.addSpacing(10)
        sv.addWidget(QLabel("<b>Confidence</b>"))
        self.lbl_legend = QLabel()
        self.lbl_legend.setWordWrap(True)
        self.lbl_legend.setTextFormat(Qt.RichText)
        sv.addWidget(self.lbl_legend)
        self.lbl_counts = QLabel("")
        self.lbl_counts.setObjectName("muted")
        self.lbl_counts.setWordWrap(True)
        sv.addWidget(self.lbl_counts)
        sv.addStretch(1)
        split.addWidget(side)
        split.setStretchFactor(0, 4)
        split.setStretchFactor(1, 1)
        split.setSizes([960, 330])
        outer.addWidget(split, 1)
        self.lbl_saved = QLabel("")
        self.statusBar().addPermanentWidget(self.lbl_saved)

    def _build_toolbar(self) -> None:
        bar = self.addToolBar("Main")
        bar.setMovable(False)

        def act(text, slot, shortcut=None, tip=None):
            a = QAction(text, self)
            if shortcut:
                a.setShortcut(shortcut)
            a.setToolTip((tip or text) + (f"  ({QKeySequence(shortcut).toString()})" if shortcut else ""))
            a.triggered.connect(lambda _=False: slot())
            bar.addAction(a)
            return a

        act("Open...", self.open_other, "Ctrl+O", "Open a project, a transcript or a WhisperX JSON result")
        act("Save", self.save_now, "Ctrl+S", "Save now (corrections are also saved automatically)")
        bar.addSeparator()
        self.act_undo = act("Undo", self.undo, "Ctrl+Z")
        self.act_redo = act("Redo", self.redo, "Ctrl+Y")
        bar.addSeparator()
        act("Find / Replace", self.show_find, "Ctrl+F")
        act("Export...", self.export_dialog, "Ctrl+E", "Export the corrected transcript")
        bar.addSeparator()
        act("Play / Pause", self.toggle_play, "Ctrl+Space")
        bar.addSeparator()
        self.act_theme = act("Dark theme", self.toggle_theme, "Ctrl+T", "Switch between light and dark")
        self.act_theme.setCheckable(True)
        self.act_theme.setChecked(theme.is_dark(self.theme_name))

    # ------------------------------------------------------------------ project

    def _load_project(self) -> None:
        p = self.project
        if p.audio is None or not Path(p.audio).is_file():
            QTimer.singleShot(0, self._ask_for_audio)
        else:
            self._attach_audio()
        self.text.project = p
        self._refresh_all()
        self._show_time(0.0)

    def _ask_for_audio(self) -> None:
        name = self.project.doc.get("source", {}).get("filename") or "the recording"
        exts = " ".join(f"*{e}" for e in sorted(MEDIA_EXTENSIONS))
        path, _ = QFileDialog.getOpenFileName(self, f"Where is {name}?", str(self.project.path.parent),
                                              f"Audio and video ({exts});;All files (*.*)")
        if path:
            self.project.audio = Path(path)
            self.project.doc.setdefault("source", {})["path"] = path
            self.project.save()
            self._attach_audio()
            self._show_time(0.0)
        else:
            self.statusBar().showMessage("No recording attached: text can be edited, but there is no playback.")

    def _attach_audio(self) -> None:
        audio = Path(self.project.audio)
        self.player.setSource(QUrl.fromLocalFile(str(audio)))
        cache = self.project.path.with_name(self.project.path.stem + ".waveform.npy")
        try:
            peaks = waveform_peaks(audio, cache)
            self.wave.set_audio(peaks, max(self.project.duration, len(peaks) / 200.0))
        except Exception as exc:
            self.statusBar().showMessage(f"Could not draw the waveform: {exc}", 8000)

    def _refresh_all(self) -> None:
        self.text.rebuild()
        self._after_edit(rebuilt=True)

    def _after_edit(self, rebuilt: bool = False) -> None:
        """Everything derived from the model: playback index, bands, speakers, counters."""
        p = self.project
        pairs = sorted((w["start"], ti, wi) for ti, t in enumerate(p.turns) for wi, w in enumerate(t["words"]))
        self._starts = [s for s, _, _ in pairs]
        self._refs = [(ti, wi) for _, ti, wi in pairs]
        self._current = (-1, -1)
        order = p.doc.get("speaker_order", [])
        self.wave.set_bands([(t["start"], t["end"],
                              theme.speaker_colour(order.index(t["speaker"]), self.theme_name)
                              if t.get("speaker") in order else QColor("#9299a6")) for t in p.turns])
        self._fill_speakers()
        words = [w for t in p.turns for w in t["words"]]
        low_align = sum(1 for w in words if low_alignment(w["word"], w.get("score")))
        low_asr = sum(1 for w in words if w.get("logprob") is not None and w["logprob"] < LOW_ASR_LOGPROB)
        has_asr = any("logprob" in w for w in words)
        dark = theme.is_dark(self.theme_name)
        self.lbl_legend.setText(
            f"<span style='text-decoration: underline; text-decoration-style: wavy; color: {'#ff6b6b' if dark else '#d92d20'}'>"
            "wavy red</span>: the speech recogniser was unsure of this passage.<br>"
            f"<span style='text-decoration: underline; color: {'#f0b35a' if dark else '#c27803'}'>dotted amber</span>: "
            "the word is probably right, but its timing could not be pinned down.")
        self.lbl_counts.setText(
            f"{len(words):,} words in {len(p.turns)} turns\n{low_asr} low recognition confidence"
            + ("" if has_asr else " (not recorded in this transcript)")
            + f"\n{low_align} low timing confidence\n{sum(1 for w in words if w.get('edited'))} corrected by hand")
        self.act_undo.setEnabled(bool(p.can_undo()))
        self.act_redo.setEnabled(bool(p.can_redo()))
        self.act_undo.setText("Undo" + (f" {p.can_undo()}" if p.can_undo() else ""))
        self.act_redo.setText("Redo" + (f" {p.can_redo()}" if p.can_redo() else ""))
        if p.dirty:
            self.lbl_saved.setText("Unsaved changes...")

    def _autosave(self) -> None:
        if self.project.dirty and self.text._pending is None:
            self.save_now(quiet=True)

    def save_now(self, quiet: bool = False) -> None:
        self.text.commit()
        try:
            self.project.save()
            self.lbl_saved.setText("All changes saved " + time.strftime("%H:%M:%S"))
        except OSError as exc:
            self.lbl_saved.setText("SAVE FAILED")
            if not quiet:
                QMessageBox.warning(self, APP_NAME, f"The project could not be saved:\n{exc}")

    def open_other(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open project, transcript or WhisperX result", str(self.project.path.parent),
            "Projects and transcripts (*.ltproj *.json)")
        if not path:
            return
        try:
            project = Project.open(Path(path))
        except ProjectError as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))
            return
        self.save_now(quiet=True)
        self.player.stop()
        self.project = project
        self.setWindowTitle(f"{project.doc.get('title', project.path.stem)} - {APP_NAME} Editor")
        self._load_project()

    # ------------------------------------------------------------------ playback

    def position(self) -> float:
        return self.player.position() / 1000.0

    def seek(self, seconds: float) -> None:
        seconds = min(max(0.0, seconds), max(self.project.duration, 0.0))
        self.player.setPosition(int(seconds * 1000))
        self._show_position(seconds, scroll=True)

    def toggle_play(self) -> None:
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def _on_state(self, state) -> None:
        self.btn_play.setText("Pause" if state == QMediaPlayer.PlayingState else "Play")

    def _on_tick(self) -> None:
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self._show_position(self.position(), scroll=self.chk_follow.isChecked())

    def word_at_time(self, seconds: float) -> tuple[int, int]:
        k = bisect.bisect_right(self._starts, seconds + 0.02) - 1
        return self._refs[k] if k >= 0 else (-1, -1)

    def _show_time(self, seconds: float) -> None:
        self.lbl_time.setText(f"{clock(seconds, True)} / {clock(self.project.duration)}")

    def _show_position(self, seconds: float, scroll: bool) -> None:
        self.wave.set_position(seconds)
        self._show_time(seconds)
        ref = self.word_at_time(seconds)
        if ref != self._current:
            self._current = ref
            self.text.highlight(ref[0], ref[1], scroll)

    def _on_word_clicked(self, turn: int, word: int) -> None:
        words = self.project.turns[turn]["words"] if 0 <= turn < len(self.project.turns) else []
        if words:
            self.seek(words[min(word, len(words) - 1)]["start"])

    def _on_selection(self, start: float, end: float) -> None:
        if start < 0:
            self.lbl_sel.setText("Drag on the waveform to select a passage")
            self.btn_redo_sel.setEnabled(False)
        else:
            self.lbl_sel.setText(f"Selected {clock(start, True)} - {clock(end, True)}  ({end - start:.1f} s)")
            self.btn_redo_sel.setEnabled(self._redo_proc is None and self.project.audio is not None)

    # ------------------------------------------------------------------ undo / redo

    def undo(self) -> None:
        self.text.commit()
        label = self.project.undo()
        if label:
            self._refresh_all()
            self.statusBar().showMessage(f"Undid: {label}", 3000)

    def redo(self) -> None:
        self.text.commit()
        label = self.project.redo()
        if label:
            self._refresh_all()
            self.statusBar().showMessage(f"Redid: {label}", 3000)

    # ------------------------------------------------------------------ speakers

    def _fill_speakers(self) -> None:
        p = self.project
        order = p.doc.get("speaker_order", [])
        counts = {label: 0 for label in order}
        for t in p.turns:
            if t.get("speaker") in counts:
                counts[t["speaker"]] += len(t["words"])
        self.spk.setRowCount(len(order))
        for row, label in enumerate(order):
            chip = QTableWidgetItem("   ")
            chip.setBackground(theme.speaker_colour(row, self.theme_name))
            chip.setFlags(Qt.ItemIsEnabled)
            self.spk.setItem(row, 0, chip)
            edit = QLineEdit(p.doc["speakers"][label].get("name") or "")
            edit.setPlaceholderText(p.doc["speakers"][label].get("display", label))
            edit.editingFinished.connect(lambda lab=label, e=edit: self.rename_speaker(lab, e.text()))
            self.spk.setCellWidget(row, 1, edit)
            item = QTableWidgetItem(f"{counts[label]:,}")
            item.setFlags(Qt.ItemIsEnabled)
            self.spk.setItem(row, 2, item)
            btn = QToolButton()
            btn.setText("Merge")
            btn.setPopupMode(QToolButton.InstantPopup)
            menu = QMenu(btn)
            for other in order:
                if other != label:
                    menu.addAction(f"Merge into {p.speaker_label(other)}",
                                   lambda s=label, t=other: self.merge_speakers(s, t))
            btn.setMenu(menu)
            btn.setEnabled(len(order) > 1)
            self.spk.setCellWidget(row, 3, btn)

    def rename_speaker(self, label: str, name: str) -> None:
        self.text.commit()
        if self.project.rename_speaker(label, name):
            self._refresh_all()

    def merge_speakers(self, source: str, target: str) -> None:
        self.text.commit()
        if self.project.merge_speakers(source, target):
            self._refresh_all()

    def add_speaker(self) -> str:
        self.text.commit()
        label = self.project.add_speaker()
        self._refresh_all()
        return label

    def assign_turn(self, turn: int, label: Optional[str]) -> None:
        self.text.commit()
        if self.project.assign_turn(turn, label):
            self._refresh_all()

    def _turn_menu(self, global_pos, turn: int, word: int) -> None:
        self.text.commit()
        p = self.project
        if not 0 <= turn < len(p.turns):
            return
        menu = QMenu(self)
        t = p.turns[turn]
        menu.addAction("Play from here", lambda: (self._on_word_clicked(turn, max(word, 0)), self.player.play()))
        sub = menu.addMenu("Assign this turn to")
        for label in p.doc.get("speaker_order", []):
            a = sub.addAction(p.speaker_label(label), lambda lab=label: self.assign_turn(turn, lab))
            a.setCheckable(True)
            a.setChecked(t.get("speaker") == label)
        sub.addSeparator()
        sub.addAction("New speaker", lambda: self.assign_turn(turn, self.project.add_speaker()))
        if word > 0:
            menu.addAction("Split turn before this word", lambda: self._split(turn, word))
        if turn > 0:
            menu.addAction("Join with previous turn", lambda: self._join(turn))
        menu.addSeparator()
        menu.addAction("Select this turn on the waveform", lambda: self.wave.set_selection((t["start"], t["end"])))
        menu.addAction("Re-transcribe this turn...", lambda: (self.wave.set_selection((t["start"], t["end"])),
                                                             self.retranscribe_selection()))
        menu.exec(global_pos)

    def _split(self, turn: int, word: int) -> None:
        if self.project.split_turn(turn, word):
            self._refresh_all()

    def _join(self, turn: int) -> None:
        if self.project.merge_with_previous(turn):
            self._refresh_all()

    # ------------------------------------------------------------------ find / replace

    def show_find(self) -> None:
        self.findbar.setVisible(True)
        selected = self.text.textCursor().selectedText()
        if selected and " " not in selected:
            self.ed_find.setText(selected)
        self.ed_find.setFocus()
        self.ed_find.selectAll()

    def _find_flags(self, backward: bool):
        from PySide6.QtGui import QTextDocument

        flags = QTextDocument.FindFlag(0)
        if backward:
            flags |= QTextDocument.FindBackward
        if self.chk_case.isChecked():
            flags |= QTextDocument.FindCaseSensitively
        if self.chk_word.isChecked():
            flags |= QTextDocument.FindWholeWords
        return flags

    def find_next(self, backward: bool = False) -> bool:
        needle = self.ed_find.text()
        if not needle:
            return False
        self.text.commit()
        flags = self._find_flags(backward)
        for attempt in range(2 * max(len(self.project.turns), 1) + 2):
            if not self.text.find(needle, flags):
                if attempt == 0:      # wrap around once
                    c = self.text.textCursor()
                    c.movePosition(QTextCursor.End if backward else QTextCursor.Start)
                    self.text.setTextCursor(c)
                    if not self.text.find(needle, flags):
                        break
                else:
                    break
            if self.text.textCursor().block().blockNumber() % 2 == 1:    # skip speaker lines
                self.lbl_find.setText("")
                return True
        self.lbl_find.setText("Not found")
        return False

    def replace_one(self) -> None:
        c = self.text.textCursor()
        needle = self.ed_find.text()
        same = c.selectedText() == needle if self.chk_case.isChecked() else c.selectedText().lower() == needle.lower()
        if needle and c.hasSelection() and same and c.block().blockNumber() % 2 == 1:
            c.insertText(self.ed_replace.text())
            self.text.commit()
        self.find_next(False)

    def replace_all(self) -> int:
        self.text.commit()
        n = self.project.replace_all(self.ed_find.text(), self.ed_replace.text(), self.chk_case.isChecked(),
                                     self.chk_word.isChecked())
        if n:
            self._refresh_all()
        self.lbl_find.setText(f"{n} replaced" if n else "Not found")
        return n

    # ------------------------------------------------------------------ export

    def export_dialog(self) -> None:
        self.text.commit()
        folder = self.project.path.parent
        dlg = ExportDialog(self, folder, self.settings.get("editor_formats", ["txt", "md", "docx", "srt", "json"]))
        if dlg.exec() != QDialog.Accepted:
            return
        if not dlg.formats():
            QMessageBox.information(self, APP_NAME, "Nothing was exported: no format was ticked.")
            return
        written = self.export_to(dlg.folder(), dlg.formats())
        if written is None:
            return
        self.settings["editor_formats"] = dlg.formats()
        save_settings(self.settings)
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Information)
        box.setWindowTitle("Export finished")
        box.setText(f"{len(written)} file(s) saved in:\n{dlg.folder()}")
        box.setInformativeText("\n".join(Path(x).name for x in written.values()))
        open_btn = box.addButton("Open folder", QMessageBox.ActionRole)
        box.addButton(QMessageBox.Ok)
        box.exec()
        if box.clickedButton() is open_btn:
            from PySide6.QtGui import QDesktopServices

            QDesktopServices.openUrl(QUrl.fromLocalFile(str(dlg.folder())))

    def export_to(self, folder: Path, formats: list[str]) -> Optional[dict]:
        """Write the corrected transcript; returns {format: path}, or None after telling the user why not."""
        self.text.commit()
        try:
            folder.mkdir(parents=True, exist_ok=True)
            written = self.project.export(formats, folder)
        except OSError as exc:
            QMessageBox.warning(self, APP_NAME, "Export failed. If one of the files is open in Word or another "
                                f"program, close it and try again.\n\n{exc}")
            return None
        self.save_now(quiet=True)
        self.statusBar().showMessage(f"Exported {len(written)} file(s) to {folder}", 10000)
        return written

    # ------------------------------------------------------------------ theme

    def toggle_theme(self) -> None:
        self.theme_name = "light" if theme.is_dark(self.theme_name) else "dark"
        self.settings = load_settings()
        self.settings["theme"] = self.theme_name
        save_settings(self.settings)
        self.apply_theme(self.theme_name)
        if callable(self._on_theme):
            self._on_theme(self.theme_name)

    def apply_theme(self, name: str) -> None:
        self.theme_name = name
        theme.apply(QApplication.instance(), self._base_qss, name)
        self.act_theme.setChecked(theme.is_dark(name))
        self.wave.set_theme(name)
        self.text.theme_name = name
        self._refresh_all()

    # ------------------------------------------------------------------ re-transcribe

    def retranscribe_selection(self, options: Optional[dict] = None) -> bool:
        """Transcribe the selected audio again in the worker process and swap the words in.
        `options` (model, beam_size, vocabulary) skips the dialog - used by the tests."""
        if self._redo_proc is not None or self._spk_proc is not None or not self.wave.selection \
                or self.project.audio is None:
            return False
        self.text.commit()
        start, end = self.wave.selection
        if options is None:
            dlg = RedoDialog(self, start, end, self.settings)
            if dlg.exec() != QDialog.Accepted:
                return False
            options = {"model": dlg.model.currentData(), "beam_size": dlg.beam.value(), "vocabulary": dlg.hint.text()}
        self.player.pause()
        work = Path(tempfile.mkdtemp(prefix="lt_redo_"))
        try:
            clip = cut_clip(Path(self.project.audio), start, end, work / "selection.wav")
        except Exception as exc:
            QMessageBox.warning(self, APP_NAME, f"Could not cut the selected audio:\n{exc}")
            return False
        before = [w["word"] for t in self.project.turns for w in t["words"] if w["end"] <= start][-30:]
        context = " ".join(filter(None, [options.get("vocabulary", "").strip(), " ".join(before)]))
        s = self.settings
        cfg = JobConfig(
            input_path=str(clip), output_dir=str(work), model=options.get("model", s.get("model", "large-v3")),
            language=self.project.doc.get("language") or s.get("language"), device=s.get("device", "cuda"),
            compute_type=s.get("compute_type", "int8_float16"), batch_size=int(s.get("batch_size", 4)),
            beam_size=int(options.get("beam_size", 5)), verbatim=False, vocabulary=context,
            verify=True, diarize=False, make_samples=False, formats=["json"])
        job_file = work / "job.json"
        job_file.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
        self._redo_ctx = {"start": start, "end": end, "work": work, "t0": time.time(), "model": cfg.model}
        self._redo_buf = b""
        self.last_redo = None
        proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        for k, v in (("PYTHONUNBUFFERED", "1"), ("PYTHONIOENCODING", "utf-8"), ("PYTHONUTF8", "1")):
            env.insert(k, v)
        proc.setProcessEnvironment(env)
        proc.setWorkingDirectory(str(ROOT))
        exe = ROOT / ".venv" / "Scripts" / "python.exe"
        import sys

        proc.setProgram(str(exe) if exe.exists() else sys.executable.replace("pythonw.exe", "python.exe"))
        proc.setArguments(["-m", "app.runner", str(job_file)])
        proc.readyReadStandardOutput.connect(self._redo_output)
        proc.finished.connect(self._redo_finished)
        self._redo_proc = proc
        self.btn_redo_sel.setEnabled(False)
        self.statusBar().showMessage(f"Re-transcribing {end - start:.1f} s with {cfg.model}: starting worker...")
        proc.start()
        return True

    def _redo_output(self) -> None:
        if self._redo_proc is None:
            return
        self._redo_buf += bytes(self._redo_proc.readAllStandardOutput())
        *lines, self._redo_buf = self._redo_buf.split(b"\n")
        for raw in lines:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("@@EVENT "):
                continue
            try:
                ev = json.loads(line[8:])
            except ValueError:
                continue
            kind = ev.get("event")
            elapsed = time.time() - self._redo_ctx["t0"]
            if kind == "stage" and ev.get("status") == "start":
                names = {"startup": "loading AI libraries", "load_audio": "decoding", "transcribe": "transcribing",
                         "align": "aligning words", "export": "finishing"}
                self.statusBar().showMessage(f"Re-transcribing: {names.get(ev['stage'], ev['stage'])}... ({elapsed:.0f} s)")
            elif kind == "done":
                self._redo_ctx["json"] = ev.get("json")
            elif kind == "error":
                self._redo_ctx["error"] = ev.get("error", "unknown error")

    def _redo_finished(self, _code: int, _status) -> None:
        self._redo_output()
        ctx, proc = self._redo_ctx, self._redo_proc
        self._redo_proc = None
        if proc is not None:
            proc.deleteLater()
        self.btn_redo_sel.setEnabled(bool(self.wave.selection))
        try:
            if ctx.get("error") or not ctx.get("json"):
                raise RuntimeError(ctx.get("error") or "the worker stopped without a result")
            data = json.loads(Path(ctx["json"]).read_text(encoding="utf-8"))
            new = []
            for turn in data.get("turns", []):
                for w in turn["words"]:
                    item = {k: v for k, v in w.items() if k in ("word", "score", "logprob", "estimated_time")}
                    item["start"] = round(min(w["start"] + ctx["start"], ctx["end"]), 3)
                    item["end"] = round(min(w["end"] + ctx["start"], ctx["end"]), 3)
                    new.append(item)
            removed = self.project.replace_range(ctx["start"], ctx["end"], new)
            self.last_redo = {"ok": True, "removed": removed, "added": len(new), "seconds": time.time() - ctx["t0"]}
            self._refresh_all()
            self.statusBar().showMessage(
                f"Re-transcribed with {ctx['model']}: {removed} words replaced by {len(new)} "
                f"in {time.time() - ctx['t0']:.0f} s. Ctrl+Z restores the old wording.", 12000)
        except Exception as exc:
            self.last_redo = {"ok": False, "error": str(exc)}
            self.statusBar().showMessage(f"Re-transcription failed: {exc}", 12000)
        finally:
            import shutil

            shutil.rmtree(ctx.get("work", ""), ignore_errors=True)

    # ------------------------------------------------------------------ re-detect speakers

    def _worker_process(self, job_file: Path) -> QProcess:
        proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        for k, v in (("PYTHONUNBUFFERED", "1"), ("PYTHONIOENCODING", "utf-8"), ("PYTHONUTF8", "1")):
            env.insert(k, v)
        proc.setProcessEnvironment(env)
        proc.setWorkingDirectory(str(ROOT))
        exe = ROOT / ".venv" / "Scripts" / "python.exe"
        import sys

        proc.setProgram(str(exe) if exe.exists() else sys.executable.replace("pythonw.exe", "python.exe"))
        proc.setArguments(["-m", "app.runner", str(job_file)])
        return proc

    def redetect_speakers(self, options: Optional[dict] = None) -> bool:
        """Run speaker detection again on the whole recording (in the worker process) and
        re-label the existing words. `options` (num/min/max_speakers) skips the dialog - used by the tests."""
        if self._spk_proc is not None or self._redo_proc is not None:
            self.statusBar().showMessage("Wait for the current job to finish first.", 6000)
            return False
        if self.project.audio is None or not Path(self.project.audio).is_file():
            QMessageBox.information(self, APP_NAME, "Speakers can only be detected again when the recording is "
                                                    "attached. Open the project again and point it at the recording.")
            return False
        self.text.commit()
        if options is None:
            dlg = SpeakersDialog(self, len(self.project.doc.get("speaker_order", [])),
                                 self.project.doc.get("settings"))
            if dlg.exec() != QDialog.Accepted:
                return False
            options = dlg.options()
        s = self.settings
        work = Path(tempfile.mkdtemp(prefix="lt_speakers_"))
        cfg = JobConfig(
            input_path=str(self.project.audio), output_dir=str(work), model=s.get("model", "large-v3"),
            language=self.project.doc.get("language") or s.get("language"), device=s.get("device", "cuda"),
            compute_type=s.get("compute_type", "int8_float16"), align=False, diarize=True, make_samples=False,
            num_speakers=options.get("num_speakers"), min_speakers=options.get("min_speakers"),
            max_speakers=options.get("max_speakers"), formats=["json"])
        job_file = work / "job.json"
        job_file.write_text(json.dumps({"mode": "diarize", "job": cfg.to_dict(), "result": str(work / "speakers.json")}),
                            encoding="utf-8")
        self._spk_ctx = {"work": work, "t0": time.time(), "options": dict(options)}
        self._spk_buf = b""
        self.last_redetect = None
        proc = self._worker_process(job_file)
        proc.readyReadStandardOutput.connect(self._spk_output)
        proc.finished.connect(self._spk_finished)
        self._spk_proc = proc
        self.btn_redetect.setEnabled(False)
        self.btn_redo_sel.setEnabled(False)
        self.statusBar().showMessage("Detecting speakers again: starting worker...")
        proc.start()
        return True

    def _spk_output(self) -> None:
        if self._spk_proc is None:
            return
        self._spk_buf += bytes(self._spk_proc.readAllStandardOutput())
        *lines, self._spk_buf = self._spk_buf.split(b"\n")
        for raw in lines:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("@@EVENT "):
                continue
            try:
                ev = json.loads(line[8:])
            except ValueError:
                continue
            kind = ev.get("event")
            elapsed = time.time() - self._spk_ctx["t0"]
            names = {"startup": "loading AI libraries", "load_audio": "decoding", "diarize": "listening for speakers"}
            if kind == "stage" and ev.get("status") == "start":
                self._spk_ctx["stage"] = names.get(ev["stage"], ev["stage"])
                self.statusBar().showMessage(f"Detecting speakers: {self._spk_ctx['stage']}... ({elapsed:.0f} s)")
            elif kind == "progress" and ev.get("stage") == "diarize":
                self.statusBar().showMessage(f"Detecting speakers: listening for speakers {ev.get('pct', 0):.0f}% "
                                             f"({elapsed:.0f} s)")
            elif kind == "done":
                self._spk_ctx["json"] = ev.get("json")
            elif kind == "error":
                self._spk_ctx["error"] = ev.get("error", "unknown error")

    def _spk_finished(self, _code: int, _status) -> None:
        self._spk_output()
        ctx, proc = self._spk_ctx, self._spk_proc
        self._spk_proc = None
        if proc is not None:
            proc.deleteLater()
        self.btn_redetect.setEnabled(True)
        self.btn_redo_sel.setEnabled(bool(self.wave.selection))
        try:
            if ctx.get("error") or not ctx.get("json"):
                raise RuntimeError(ctx.get("error") or "the worker stopped without a result")
            detected = json.loads(Path(ctx["json"]).read_text(encoding="utf-8"))
            self.apply_detection(detected, ctx["options"], time.time() - ctx["t0"])
        except Exception as exc:
            self.last_redetect = {"ok": False, "error": str(exc)}
            self.statusBar().showMessage(f"Speaker detection failed: {exc}", 15000)
            QMessageBox.warning(self, APP_NAME, f"Speakers could not be detected again:\n{exc}")
        finally:
            import shutil

            shutil.rmtree(ctx.get("work", ""), ignore_errors=True)

    def busy(self) -> bool:
        """A worker job of this window (re-transcribe, re-detect) is running."""
        return self._spk_proc is not None or self._redo_proc is not None

    def apply_detection(self, detected: dict, options: Optional[dict] = None,
                        seconds: Optional[float] = None) -> int:
        """Re-label the words from a finished speaker detection (this window's own, or one the
        dashboard ran for the same transcript). Undoable with Ctrl+Z. Returns the speaker count."""
        self.text.commit()
        options = {k: (options or {}).get(k) for k in ("num_speakers", "min_speakers", "max_speakers")}
        before = len(self.project.doc.get("speaker_order", []))
        found = self.project.apply_diarization(
            detected["diarization"], exclusive=detected.get("diarization_exclusive"),
            voice=detected.get("voice"), **options)
        self.project.save()
        self.last_redetect = {"ok": True, "before": before, "speakers": found, "seconds": seconds}
        self._refresh_all()
        from .postprocess import speaker_check_text

        voices = speaker_check_text(self.project.doc.get("stats", {}).get("speaker_check"))
        self.statusBar().showMessage(
            f"Speakers detected again: {found} speaker{'s' if found != 1 else ''} (was {before})"
            + (f" in {seconds:.0f} s" if seconds is not None else "") + (f"; {voices}" if voices else "")
            + ". Ctrl+Z restores the previous speakers.", 15000)
        return found

    # ------------------------------------------------------------------ closing

    def closeEvent(self, event):  # noqa: N802
        self.text.commit()
        for proc in (self._redo_proc, self._spk_proc):
            if proc is not None:
                proc.kill()
        self.player.stop()
        try:
            self.project.save()
        except OSError:
            pass
        event.accept()


def open_editor(path: Path, base_qss: str = "", on_theme=None, parent=None) -> Optional[EditorWindow]:
    try:
        project = Project.open(Path(path))
    except ProjectError as exc:
        QMessageBox.warning(parent, APP_NAME, str(exc))
        return None
    return EditorWindow(project, base_qss, on_theme)
