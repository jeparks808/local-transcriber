"""Local Transcriber - desktop interface.

The window never imports the AI libraries itself: each batch runs in a separate worker
process (`python -m app.runner`), which keeps the interface responsive, lets Cancel work
instantly, and guarantees that GPU memory is fully released when a batch ends.
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QByteArray, QEvent, QObject, QProcess, QProcessEnvironment, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QDesktopServices, QFont, QIcon, QPalette
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
    QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter,
    QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from . import __version__, theme, updatecheck
from .sysmon import SystemMonitor
from .config import (
    APP_NAME, COMPUTE_TYPES, CONFIG_DIR, DEFAULT_SETTINGS, LOG_DIR, MEDIA_EXTENSIONS, MODEL_CHOICES,
    OUTPUT_DIR, PRESETS, ROOT, JobConfig, load_settings, save_settings,
)

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

STAGE_LABELS = {
    "startup": "Loading AI libraries",
    "load_audio": "Decoding audio",
    "transcribe": "Transcribing speech",
    "align": "Aligning word timestamps",
    "diarize": "Identifying speakers",
    "export": "Writing transcript files",
}
# Seconds of work per second of audio, measured on the RTX 4060 Laptop GPU; refined after each run.
DEFAULT_RATES = {"transcribe": 0.033, "align": 0.009, "diarize": 0.030}
CPU_RATES = {"transcribe": 0.9, "align": 0.08, "diarize": 0.5}
STARTUP_SEC = 18.0
DETECTING = "Detecting speakers"      # status of a finished file while its speakers are detected again
DETECT_LABELS = {"starting": "Starting", "startup": "Loading AI libraries", "load_audio": "Decoding audio",
                 "diarize": "Listening for speakers", "relabel": "Rewriting the transcript files"}

LANGUAGES = [
    ("English", "en"), ("Detect automatically", None), ("Spanish", "es"), ("French", "fr"), ("German", "de"),
    ("Italian", "it"), ("Portuguese", "pt"), ("Dutch", "nl"), ("Polish", "pl"), ("Russian", "ru"),
    ("Ukrainian", "uk"), ("Turkish", "tr"), ("Arabic", "ar"), ("Hindi", "hi"), ("Japanese", "ja"),
    ("Korean", "ko"), ("Chinese", "zh"), ("Vietnamese", "vi"), ("Tagalog", "tl"),
]
FORMAT_LABELS = {"txt": "Plain text (.txt)", "md": "Markdown (.md)", "json": "JSON with word times (.json)",
                 "srt": "Subtitles (.srt)"}

QSS = """
QWidget#central { background: #f4f5f7; }
QGroupBox { background: #ffffff; border: 1px solid #d9dce3; border-radius: 8px; margin-top: 16px;
            padding: 12px 10px 8px 10px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #30343c; }
QPushButton { padding: 6px 14px; border: 1px solid #c3c8d2; border-radius: 6px; background: #ffffff; }
QPushButton:hover { background: #eef2fb; }
QPushButton:disabled { color: #9aa0ab; background: #f0f1f4; }
QPushButton#primary { background: #2f6fed; color: white; border: 1px solid #2459c4; font-weight: 600;
                      padding: 8px 22px; }
QPushButton#primary:hover { background: #2459c4; }
QPushButton#primary:disabled { background: #a9c0f3; border-color: #a9c0f3; color: #f4f6fb; }
QPushButton#play { padding: 3px 9px; }
QLabel#drop { border: 2px dashed #a8b0c0; border-radius: 10px; background: #fbfcfe; color: #4a5160;
              padding: 16px; font-size: 11pt; }
QLabel#drop[active="true"] { border-color: #2f6fed; background: #eaf1ff; }
QLabel#banner { background: #fff4d6; border: 1px solid #e8c770; border-radius: 6px; padding: 8px 10px; color: #5c4400; }
QLabel#muted { color: #666c78; }
QProgressBar { border: 1px solid #c9cdd6; border-radius: 5px; background: #ffffff; text-align: center;
               min-height: 18px; }
QProgressBar::chunk { background: #2f6fed; border-radius: 4px; }
QProgressBar#vram::chunk { background: #1d9a6c; }
QTableWidget { background: #ffffff; border: 1px solid #d9dce3; border-radius: 6px; gridline-color: #eceef2; }
QHeaderView::section { background: #f0f2f6; border: none; border-bottom: 1px solid #d9dce3; padding: 5px 8px;
                       font-weight: 600; }
QPlainTextEdit { background: #ffffff; border: 1px solid #d9dce3; border-radius: 6px; }
QScrollArea { border: none; background: transparent; }
"""


def clock(seconds: Optional[float]) -> str:
    if seconds is None:
        return "--:--"
    seconds = max(0, int(round(seconds)))
    h, m, s = seconds // 3600, seconds % 3600 // 60, seconds % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def venv_python() -> str:
    exe = ROOT / ".venv" / "Scripts" / "python.exe"
    return str(exe) if exe.exists() else sys.executable.replace("pythonw.exe", "python.exe")


def probe_duration(path: Path) -> Optional[float]:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=20, creationflags=_NO_WINDOW,
        ).stdout.strip()
        return float(out) if out else None
    except Exception:
        return None


class Job:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.duration: Optional[float] = None
        self.status = "Queued"
        self.progress = 0.0
        self.json_path: Optional[Path] = None
        self.out_dir: Optional[Path] = None
        self.error: Optional[str] = None
        self.detail = ""


class DropLabel(QLabel):
    def __init__(self, window: "MainWindow"):
        super().__init__("Drop audio or video files here\nor click to choose files")
        self.window_ = window
        self.setObjectName("drop")
        self.setAlignment(Qt.AlignCenter)
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(84)

    def mousePressEvent(self, event):  # noqa: N802 (Qt naming)
        self.window_.choose_files()


class SettingsScroll(QScrollArea):
    """Always wide enough for its contents and the scroll bar, which would otherwise cover the
    right edge of every box as soon as the window is too low to show all the settings."""

    def __init__(self):
        super().__init__()
        self.setMinimumWidth(400)

    def eventFilter(self, watched, event):  # noqa: N802
        if event.type() == QEvent.LayoutRequest and watched is self.widget():      # its contents changed size
            self.setMinimumWidth(max(400, watched.minimumSizeHint().width()
                                     + self.verticalScrollBar().sizeHint().width() + 2 * self.frameWidth()))
        return super().eventFilter(watched, event)


class _UpdateBridge(QObject):
    """Hands the update checker's results from its thread to the window's thread."""
    found = Signal(object)
    message = Signal(str)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = load_settings()
        self.jobs: list[Job] = []
        self.batch: list[Job] = []
        self.current: Optional[Job] = None
        self.proc: Optional[QProcess] = None
        self.gpu_proc: Optional[QProcess] = None
        self.doc: Optional[dict] = None
        self.doc_job: Optional[Job] = None
        self.stage: Optional[str] = None
        self.stage_started = 0.0
        self.stage_pct = 0.0
        self.stages_finished: dict[str, float] = {}
        self.batch_started = 0.0
        self.first_job_in_worker = True
        self.cancelled = False
        self._stdout_buf = b""
        self._gpu_buf = b""
        self._stderr_tail: list[str] = []
        self._loading = False
        self._name_edits: dict[str, QLineEdit] = {}
        self._spk_proc: Optional[QProcess] = None    # speaker re-detection for one finished transcript
        self._spk_ctx: dict = {}
        self._spk_buf = b""
        self.last_redetect: Optional[dict] = None    # outcome of the last re-detection (tests read it)
        self.on_batch_finished = None           # test hook
        self._update_pending = None              # an update found while a transcription was running
        self._checker: Optional[updatecheck.Checker] = None

        self.setWindowTitle(APP_NAME)
        icon = ROOT / "app" / "assets" / "icon.ico"
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))
        self.setAcceptDrops(True)
        self._build_ui()
        self._build_menu()
        self._load_settings_into_ui()
        self._restore_geometry()
        self._start_gpu_monitor()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(500)
        self._refresh_buttons()
        self.log(f"{APP_NAME} {__version__} ready. Everything is processed on this computer.")

    # ------------------------------------------------------------------ construction

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("central")
        self.setCentralWidget(central)
        outer = QHBoxLayout(central)
        outer.setContentsMargins(12, 10, 12, 10)
        splitter = QSplitter(Qt.Horizontal)
        outer.addWidget(splitter)

        # ---- left: queue, progress, results
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 6, 0)
        self.drop = DropLabel(self)
        lv.addWidget(self.drop)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["File", "Length", "Status", "Progress"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for col in (1, 2, 3):
            self.table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setMinimumHeight(110)
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        lv.addWidget(self.table, 2)

        row = QHBoxLayout()
        self.btn_add = QPushButton("Add files...")
        self.btn_add.clicked.connect(self.choose_files)
        self.btn_remove = QPushButton("Remove")
        self.btn_remove.clicked.connect(self.remove_selected)
        self.btn_clear = QPushButton("Clear finished")
        self.btn_clear.clicked.connect(self.clear_finished)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.cancel)
        self.btn_start = QPushButton("Start transcription")
        self.btn_start.setObjectName("primary")
        self.btn_start.clicked.connect(self.start)
        for b in (self.btn_add, self.btn_remove, self.btn_clear):
            row.addWidget(b)
        row.addStretch(1)
        row.addWidget(self.btn_cancel)
        row.addWidget(self.btn_start)
        lv.addLayout(row)

        prog = QGroupBox("Progress")
        pv = QVBoxLayout(prog)
        self.lbl_stage = QLabel("Idle")
        self.bar_file = QProgressBar()
        self.bar_file.setRange(0, 1000)
        self.lbl_batch = QLabel("")
        self.lbl_batch.setObjectName("muted")
        self.bar_batch = QProgressBar()
        self.bar_batch.setRange(0, 1000)
        self.lbl_time = QLabel("Elapsed --:--   |   Remaining --:--")
        pv.addWidget(self.lbl_stage)
        pv.addWidget(self.bar_file)
        chips = QHBoxLayout()
        self.stage_chips: dict[str, QLabel] = {}
        for key, label in (("transcribe", "Transcription"), ("align", "Alignment"), ("diarize", "Speakers"),
                           ("export", "Export")):
            chip = QLabel(f"{label}: waiting")
            chip.setObjectName("muted")
            chip.setProperty("stage_label", label)
            self.stage_chips[key] = chip
            chips.addWidget(chip, 1)
        pv.addLayout(chips)
        pv.addWidget(self.lbl_batch)
        pv.addWidget(self.bar_batch)
        pv.addWidget(self.lbl_time)
        gpu_row = QHBoxLayout()
        self.lbl_gpu = QLabel("Looking for an NVIDIA GPU...")
        self.lbl_gpu.setObjectName("muted")
        self.bar_util = QProgressBar()
        self.bar_util.setRange(0, 100)
        self.bar_util.setFormat("GPU load %v%")
        self.bar_util.setToolTip("How busy the graphics card is right now.")
        self.bar_vram = QProgressBar()
        self.bar_vram.setObjectName("vram")
        self.bar_vram.setRange(0, 100)
        self.bar_vram.setFormat("VRAM -")
        self.bar_vram.setToolTip("Graphics memory in use by all applications.")
        gpu_row.addWidget(self.lbl_gpu)
        gpu_row.addWidget(self.bar_util, 1)
        gpu_row.addWidget(self.bar_vram, 1)
        pv.addLayout(gpu_row)
        sys_row = QHBoxLayout()
        lbl_sys = QLabel("This computer")
        lbl_sys.setObjectName("muted")
        lbl_sys.setMinimumWidth(self.lbl_gpu.sizeHint().width())
        self.bar_cpu = QProgressBar()
        self.bar_cpu.setRange(0, 100)
        self.bar_cpu.setFormat("CPU %v%")
        self.bar_ram = QProgressBar()
        self.bar_ram.setObjectName("vram")
        self.bar_ram.setRange(0, 100)
        self.bar_ram.setFormat("Memory -")
        sys_row.addWidget(lbl_sys)
        sys_row.addWidget(self.bar_cpu, 1)
        sys_row.addWidget(self.bar_ram, 1)
        pv.addLayout(sys_row)
        self.sysmon = SystemMonitor()
        self._sys_tick = 0
        lv.addWidget(prog)

        self.tabs = QTabWidget()
        lv.addWidget(self.tabs, 3)

        # transcript tab
        t = QWidget()
        tv = QVBoxLayout(t)
        self.banner = QLabel("")
        self.banner.setObjectName("banner")
        self.banner.setWordWrap(True)
        self.banner.setVisible(False)
        tv.addWidget(self.banner)
        self.txt_view = QPlainTextEdit()
        self.txt_view.setReadOnly(True)
        self.txt_view.setPlaceholderText("Finished transcripts appear here. Select a finished file in the list above.")
        tv.addWidget(self.txt_view)
        brow = QHBoxLayout()
        self.open_buttons: dict[str, QPushButton] = {}
        for fmt, label in (("txt", "Open TXT"), ("docx", "Open Word"), ("md", "Open Markdown"), ("srt", "Open SRT"),
                           ("json", "Open JSON")):
            b = QPushButton(label)
            b.clicked.connect(lambda _=False, f=fmt: self.open_output(f))
            self.open_buttons[fmt] = b
            brow.addWidget(b)
        brow.addStretch(1)
        self.btn_editor = QPushButton("Open in editor")
        self.btn_editor.setObjectName("primary")
        self.btn_editor.setToolTip("Listen, correct the text, fix speakers and export - with the audio in sync.")
        self.btn_editor.clicked.connect(self.open_in_editor)
        brow.addWidget(self.btn_editor)
        self.btn_export = QPushButton("Export...")
        self.btn_export.setToolTip("Save this transcript as Word, text, Markdown, subtitles and JSON in a folder you choose.")
        self.btn_export.clicked.connect(self.export_transcript)
        brow.addWidget(self.btn_export)
        self.btn_folder = QPushButton("Show files")
        self.btn_folder.setToolTip("Open the folder that holds this transcript's files in File Explorer.")
        self.btn_folder.clicked.connect(self.open_result_folder)
        brow.addWidget(self.btn_folder)
        tv.addLayout(brow)
        self.tabs.addTab(t, "Transcript")

        # speakers tab
        s = QWidget()
        sv = QVBoxLayout(s)
        hint = QLabel("Play a sample for each speaker, type the person's name, then click Apply names. "
                      "Every export is rewritten with the names - nothing is re-transcribed.")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        sv.addWidget(hint)
        self.spk_table = QTableWidget(0, 4)
        self.spk_table.setHorizontalHeaderLabels(["Speaker", "Name", "Speaking time", "Listen"])
        self.spk_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        for col in (0, 2, 3):
            self.spk_table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self.spk_table.verticalHeader().setVisible(False)
        self.spk_table.setSelectionMode(QAbstractItemView.NoSelection)
        sv.addWidget(self.spk_table)
        self.lbl_playing = QLabel("")
        self.lbl_playing.setWordWrap(True)
        sv.addWidget(self.lbl_playing)
        self.lbl_detect = QLabel("")
        self.lbl_detect.setWordWrap(True)
        self.lbl_detect.setObjectName("muted")
        sv.addWidget(self.lbl_detect)
        self.bar_detect = QProgressBar()
        self.bar_detect.setRange(0, 1000)
        self.bar_detect.setFormat("%p%")
        self.bar_detect.setVisible(False)
        sv.addWidget(self.bar_detect)
        srow = QHBoxLayout()
        self.btn_stop = QPushButton("Stop playback")
        self.btn_stop.clicked.connect(self.stop_playback)
        self.btn_redetect = QPushButton("Re-detect speakers...")
        self.btn_redetect.clicked.connect(self._redetect_clicked)
        self.btn_apply = QPushButton("Apply names")
        self.btn_apply.setObjectName("primary")
        self.btn_apply.clicked.connect(self.apply_names)
        srow.addWidget(self.btn_stop)
        srow.addWidget(self.btn_redetect)
        srow.addStretch(1)
        srow.addWidget(self.btn_apply)
        sv.addLayout(srow)
        self.tabs.addTab(s, "Speakers")

        # log tab
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)
        mono = QFont("Consolas")
        mono.setPointSize(9)
        self.log_view.setFont(mono)
        self.tabs.addTab(self.log_view, "Activity log")

        splitter.addWidget(left)

        # ---- right: settings
        panel = QWidget()
        rv = QVBoxLayout(panel)
        rv.setContentsMargins(6, 0, 4, 0)

        g = QGroupBox("Transcription")
        f = QFormLayout(g)
        self.cmb_model = QComboBox()
        for name, desc in MODEL_CHOICES.items():
            self.cmb_model.addItem(f"{name}  -  {desc}", name)
        self.cmb_lang = QComboBox()
        for label, code in LANGUAGES:
            self.cmb_lang.addItem(label, code)
        self.chk_verbatim = QCheckBox("Hint to keep filler words (not recommended)")
        self.ed_vocab = QLineEdit()
        self.ed_vocab.setPlaceholderText("Optional: names or jargon, e.g. Alex, Sam, Acme Corp")
        self.chk_verify = QCheckBox("Double-check for skipped speech")
        self.chk_verify.setToolTip(
            "Hints such as filler words or names occasionally make Whisper skip a phrase.\n"
            "With this on, the recording is transcribed a second time without hints and anything\n"
            "the first pass skipped is put back. Roughly doubles the transcription stage.\n"
            "Has no effect when 'Keep filler words' is off and 'Names & terms' is empty.")
        f.addRow("Model", self.cmb_model)
        f.addRow("Language", self.cmb_lang)
        f.addRow("", self.chk_verbatim)
        f.addRow("Names && terms", self.ed_vocab)
        f.addRow("", self.chk_verify)
        rv.addWidget(g)

        g = QGroupBox("Speakers")
        f = QFormLayout(g)
        self.chk_diarize = QCheckBox("Label who is speaking")
        self.cmb_spk = QComboBox()
        self.cmb_spk.addItem("Detect automatically", "auto")
        self.cmb_spk.addItem("Exact number", "exact")
        self.cmb_spk.addItem("Between min and max", "range")
        self.sp_num = QSpinBox()
        self.sp_num.setRange(1, 20)
        self.sp_min = QSpinBox()
        self.sp_min.setRange(1, 20)
        self.sp_max = QSpinBox()
        self.sp_max.setRange(1, 20)
        cnt = QHBoxLayout()
        self.lbl_num = QLabel("Speakers")
        self.lbl_min = QLabel("Min")
        self.lbl_max = QLabel("Max")
        for w in (self.lbl_num, self.sp_num, self.lbl_min, self.sp_min, self.lbl_max, self.sp_max):
            cnt.addWidget(w)
        cnt.addStretch(1)
        f.addRow("", self.chk_diarize)
        f.addRow("Count", self.cmb_spk)
        f.addRow("", cnt)
        rv.addWidget(g)

        g = QGroupBox("GPU && performance")
        f = QFormLayout(g)
        self.cmb_preset = QComboBox()
        for name in PRESETS:
            self.cmb_preset.addItem(name, name)
        self.cmb_preset.addItem("Custom", "Custom")
        self.cmb_device = QComboBox()
        self.cmb_device.addItem("NVIDIA GPU (CUDA)", "cuda")
        self.cmb_device.addItem("CPU only", "cpu")
        self.cmb_compute = QComboBox()
        for c in COMPUTE_TYPES:
            self.cmb_compute.addItem(c, c)
        self.sp_batch = QSpinBox()
        self.sp_batch.setRange(1, 32)
        self.sp_batch.setToolTip("Audio chunks processed at once. Higher is faster but uses more VRAM.\n"
                                 "It is lowered automatically if the GPU runs out of memory.")
        self.sp_beam = QSpinBox()
        self.sp_beam.setRange(1, 10)
        self.sp_beam.setToolTip("Search width. 5 is the accuracy default; 1 is faster and uses less memory.")
        self.chk_unload = QCheckBox("Free GPU memory between stages")
        f.addRow("Preset", self.cmb_preset)
        f.addRow("Device", self.cmb_device)
        f.addRow("Precision", self.cmb_compute)
        f.addRow("Batch size", self.sp_batch)
        f.addRow("Beam size", self.sp_beam)
        f.addRow("", self.chk_unload)
        rv.addWidget(g)

        g = QGroupBox("Output")
        ov = QVBoxLayout(g)
        orow = QHBoxLayout()
        self.ed_out = QLineEdit()
        b = QPushButton("Browse...")
        b.clicked.connect(self.choose_output_dir)
        orow.addWidget(self.ed_out)
        orow.addWidget(b)
        ov.addLayout(orow)
        self.fmt_checks: dict[str, QCheckBox] = {}
        for fmt, label in FORMAT_LABELS.items():
            c = QCheckBox(label)
            self.fmt_checks[fmt] = c
            ov.addWidget(c)
        self.chk_open = QCheckBox("Open the folder when a batch finishes")
        ov.addWidget(self.chk_open)
        rv.addWidget(g)

        rv.addStretch(1)

        for combo in (self.cmb_model, self.cmb_lang, self.cmb_spk, self.cmb_preset, self.cmb_device,
                      self.cmb_compute):
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(16)
            combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        scroll = SettingsScroll()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(panel)
        splitter.addWidget(scroll)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([760, 410])

        # change tracking
        for w in (self.cmb_model, self.cmb_lang, self.cmb_spk, self.cmb_device, self.cmb_compute):
            w.currentIndexChanged.connect(self._on_setting_changed)
        self.cmb_preset.currentIndexChanged.connect(self._on_preset_changed)
        for w in (self.sp_num, self.sp_min, self.sp_max, self.sp_batch, self.sp_beam):
            w.valueChanged.connect(self._on_setting_changed)
        for w in (self.chk_verbatim, self.chk_verify, self.chk_diarize, self.chk_unload, self.chk_open,
                  *self.fmt_checks.values()):
            w.toggled.connect(self._on_setting_changed)
        for w in (self.ed_vocab, self.ed_out):
            w.editingFinished.connect(self._on_setting_changed)

    def _build_menu(self) -> None:
        bar = self.menuBar()
        m = bar.addMenu("&File")
        self._action(m, "Add files...", self.choose_files, "Ctrl+O")
        self._action(m, "Add folder...", self.choose_folder)
        self._action(m, "Open existing transcript...", self.open_existing)
        self._action(m, "Open project or transcript in editor...", self.open_editor_dialog, "Ctrl+E")
        m.addSeparator()
        self._action(m, "Exit", self.close)
        m = bar.addMenu("&Tools")
        self._action(m, "Check installation...", self.run_doctor)
        self._action(m, "Hugging Face sign-in (speaker labels)...", self.hf_login)
        m.addSeparator()
        self._action(m, "Open output folder", lambda: self._open_path(Path(self.ed_out.text() or OUTPUT_DIR)))
        self._action(m, "Open logs folder", lambda: self._open_path(LOG_DIR))
        m.addSeparator()
        self._action(m, "Restore default settings", self.restore_defaults)
        m = bar.addMenu("&View")
        self.act_dark = self._action(m, "Dark theme", self.toggle_theme, "Ctrl+T")
        self.act_dark.setCheckable(True)
        self.act_dark.setChecked(theme.is_dark(self.settings.get("theme", "light")))
        m = bar.addMenu("&Help")
        self._action(m, "User guide", lambda: self._open_path(ROOT / "docs" / "USER_GUIDE.md"))
        self._action(m, "About", self.about)

    def _action(self, menu, text, slot, shortcut: str = "") -> QAction:
        act = QAction(text, self)
        if shortcut:
            act.setShortcut(shortcut)
        act.triggered.connect(lambda _=False: slot())
        menu.addAction(act)
        return act

    # ------------------------------------------------------------------ settings

    @staticmethod
    def _select(combo: QComboBox, value) -> None:
        idx = combo.findData(value)
        combo.setCurrentIndex(idx if idx >= 0 else 0)

    def _load_settings_into_ui(self) -> None:
        s = self.settings
        self._loading = True
        self._select(self.cmb_model, s["model"])
        self._select(self.cmb_lang, s["language"])
        self.chk_verbatim.setChecked(bool(s["verbatim"]))
        self.ed_vocab.setText(s.get("vocabulary", ""))
        self.chk_verify.setChecked(bool(s.get("verify", True)))
        self.chk_diarize.setChecked(bool(s["diarize"]))
        self._select(self.cmb_spk, s["speaker_mode"])
        self.sp_num.setValue(int(s["num_speakers"]))
        self.sp_min.setValue(int(s["min_speakers"]))
        self.sp_max.setValue(int(s["max_speakers"]))
        self._select(self.cmb_device, s["device"])
        self._select(self.cmb_compute, s["compute_type"])
        self.sp_batch.setValue(int(s["batch_size"]))
        self.sp_beam.setValue(int(s["beam_size"]))
        self.chk_unload.setChecked(bool(s["unload_between_stages"]))
        self.ed_out.setText(s["output_dir"])
        for fmt, c in self.fmt_checks.items():
            c.setChecked(fmt in s["formats"])
        self.chk_open.setChecked(bool(s["open_folder_when_done"]))
        self._loading = False
        self._sync_preset()
        self._sync_speaker_widgets()

    def _collect_settings(self) -> None:
        s = self.settings
        s["model"] = self.cmb_model.currentData()
        s["language"] = self.cmb_lang.currentData()
        s["verbatim"] = self.chk_verbatim.isChecked()
        s["vocabulary"] = self.ed_vocab.text().strip()
        s["verify"] = self.chk_verify.isChecked()
        s["diarize"] = self.chk_diarize.isChecked()
        s["speaker_mode"] = self.cmb_spk.currentData()
        s["num_speakers"] = self.sp_num.value()
        s["min_speakers"] = self.sp_min.value()
        s["max_speakers"] = max(self.sp_max.value(), self.sp_min.value())
        s["preset"] = self.cmb_preset.currentData()
        s["device"] = self.cmb_device.currentData()
        s["compute_type"] = self.cmb_compute.currentData()
        s["batch_size"] = self.sp_batch.value()
        s["beam_size"] = self.sp_beam.value()
        s["unload_between_stages"] = self.chk_unload.isChecked()
        s["output_dir"] = self.ed_out.text().strip() or str(OUTPUT_DIR)
        s["formats"] = [f for f, c in self.fmt_checks.items() if c.isChecked()]
        s["open_folder_when_done"] = self.chk_open.isChecked()

    def _on_setting_changed(self, *_args) -> None:
        if self._loading:
            return
        self._sync_preset()
        self._sync_speaker_widgets()
        self._collect_settings()
        save_settings(self.settings)

    def _on_preset_changed(self, *_args) -> None:
        if self._loading:
            return
        preset = PRESETS.get(self.cmb_preset.currentData())
        if preset:
            self._loading = True
            self._select(self.cmb_device, preset["device"])
            self._select(self.cmb_compute, preset["compute_type"])
            self.sp_batch.setValue(preset["batch_size"])
            self._loading = False
        self._collect_settings()
        save_settings(self.settings)

    def _sync_preset(self) -> None:
        current = {"device": self.cmb_device.currentData(), "compute_type": self.cmb_compute.currentData(),
                   "batch_size": self.sp_batch.value()}
        match = next((name for name, p in PRESETS.items() if p == current), "Custom")
        self._loading, was = True, self._loading
        self._select(self.cmb_preset, match)
        self._loading = was

    def _sync_speaker_widgets(self) -> None:
        on = self.chk_diarize.isChecked()
        mode = self.cmb_spk.currentData()
        self.cmb_spk.setEnabled(on)
        for w in (self.lbl_num, self.sp_num):
            w.setVisible(on and mode == "exact")
        for w in (self.lbl_min, self.sp_min, self.lbl_max, self.sp_max):
            w.setVisible(on and mode == "range")

    def restore_defaults(self) -> None:
        keep = {k: self.settings.get(k) for k in ("stage_rates", "window_geometry", "last_input_dir", "theme")}
        self.settings = json.loads(json.dumps(DEFAULT_SETTINGS))
        self.settings.update({k: v for k, v in keep.items() if v})
        self._load_settings_into_ui()
        save_settings(self.settings)
        self.log("Settings restored to defaults.")

    def _restore_geometry(self) -> None:
        self.resize(1220, 820)
        geo = self.settings.get("window_geometry")
        if geo:
            try:
                self.restoreGeometry(QByteArray(base64.b64decode(geo)))
            except Exception:
                pass

    # ------------------------------------------------------------------ queue

    def dragEnterEvent(self, event):  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self._set_drop_active(True)

    def dragLeaveEvent(self, event):  # noqa: N802
        self._set_drop_active(False)

    def dropEvent(self, event):  # noqa: N802
        self._set_drop_active(False)
        paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
        self.add_paths(paths)
        event.acceptProposedAction()

    def _set_drop_active(self, active: bool) -> None:
        self.drop.setProperty("active", "true" if active else "false")
        self.drop.style().unpolish(self.drop)
        self.drop.style().polish(self.drop)

    def choose_files(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(MEDIA_EXTENSIONS))
        start = self.settings.get("last_input_dir") or str(Path.home())
        files, _ = QFileDialog.getOpenFileNames(self, "Choose recordings", start,
                                                f"Audio and video ({exts});;All files (*.*)")
        if files:
            self.settings["last_input_dir"] = str(Path(files[0]).parent)
            self.add_paths([Path(f) for f in files], allow_any=True)

    def choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose a folder of recordings",
                                                  self.settings.get("last_input_dir") or str(Path.home()))
        if folder:
            self.settings["last_input_dir"] = folder
            self.add_paths([Path(folder)])

    def add_paths(self, paths: list[Path], allow_any: bool = False) -> int:
        files: list[Path] = []
        skipped = 0
        for p in paths:
            if p.is_dir():
                files += sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in MEDIA_EXTENSIONS)
            elif p.is_file() and (allow_any or p.suffix.lower() in MEDIA_EXTENSIONS):
                files.append(p)
            else:
                skipped += 1
        added = 0
        active = {j.path for j in self.jobs if j.status in ("Queued", "Working", DETECTING)}
        for f in files:
            if f in active:
                continue
            job = Job(f)
            job.duration = probe_duration(f)
            self.jobs.append(job)
            active.add(f)
            added += 1
        if skipped:
            self.log(f"Skipped {skipped} item(s) that are not audio or video files.")
        if added:
            self.log(f"Added {added} file(s) to the queue.")
        self._refresh_table()
        self._refresh_buttons()
        return added

    def remove_selected(self) -> None:
        rows = sorted({i.row() for i in self.table.selectedItems()}, reverse=True)
        for r in rows:
            if 0 <= r < len(self.jobs) and self.jobs[r].status not in ("Working", DETECTING):
                del self.jobs[r]
        self._refresh_table()
        self._refresh_buttons()

    def clear_finished(self) -> None:
        self.jobs = [j for j in self.jobs if j.status in ("Queued", "Working", DETECTING)]
        self._refresh_table()
        self._refresh_buttons()

    def _refresh_table(self) -> None:
        selected = self.table.currentRow()
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.jobs))
        for r, job in enumerate(self.jobs):
            values = [job.path.name, clock(job.duration) if job.duration else "", job.status,
                      f"{job.progress:.0f}%" if job.status in ("Working", DETECTING, "Done",
                                                               "Done (no speaker labels)") else ""]
            for c, v in enumerate(values):
                item = self.table.item(r, c)
                if item is None:
                    item = QTableWidgetItem()
                    self.table.setItem(r, c, item)
                item.setText(v)
                item.setToolTip(str(job.path) if c == 0 else (job.error or job.detail or ""))
        self.table.blockSignals(False)
        if 0 <= selected < len(self.jobs):
            self.table.selectRow(selected)

    def _refresh_buttons(self) -> None:
        running = self.proc is not None
        detecting = self._spk_proc is not None
        pending = any(j.status in ("Queued", "Failed", "Cancelled") for j in self.jobs)
        self.btn_start.setEnabled(not running and not detecting and pending)
        self.btn_cancel.setEnabled(running)
        self.btn_remove.setEnabled(bool(self.jobs))
        self.btn_clear.setEnabled(any(j.status not in ("Queued", "Working", DETECTING) for j in self.jobs))
        has_doc = self.doc is not None
        self.btn_apply.setEnabled(has_doc and bool(self._name_edits) and not detecting)
        self.btn_folder.setEnabled(has_doc)
        self.btn_export.setEnabled(has_doc)
        self.btn_editor.setEnabled(has_doc and not detecting)
        can_detect = has_doc and not running and self.doc_job is not None and bool(self.doc_job.json_path)
        self.btn_redetect.setEnabled(detecting or can_detect)
        # the names and clips of a transcript whose speakers are being detected are about to change
        self.spk_table.setEnabled(not (detecting and self.doc_job is self._spk_ctx.get("job")))
        self.btn_redetect.setText("Cancel detection" if detecting else "Re-detect speakers...")
        self.btn_redetect.setToolTip(
            "Stop listening. The transcript stays as it is." if detecting else
            "Wait for the transcription to finish first." if running else
            "Wrong number of speakers, or the wrong people? Listen to the recording again - counting the "
            "speakers automatically or with a number you set - without transcribing it again.")
        for fmt, b in self.open_buttons.items():
            b.setEnabled(has_doc and self._output_path(fmt) is not None)

    # ------------------------------------------------------------------ running

    def _job_config(self, job: Job) -> dict:
        s = self.settings
        mode = s["speaker_mode"]
        cfg = JobConfig(
            input_path=str(job.path), output_dir=s["output_dir"], model=s["model"], language=s["language"],
            device=s["device"], compute_type=s["compute_type"], batch_size=int(s["batch_size"]),
            beam_size=int(s["beam_size"]), verbatim=bool(s["verbatim"]), vocabulary=s.get("vocabulary", ""),
            verify=bool(s.get("verify", True)), diarize=bool(s["diarize"]),
            num_speakers=int(s["num_speakers"]) if mode == "exact" else None,
            min_speakers=int(s["min_speakers"]) if mode == "range" else None,
            max_speakers=int(s["max_speakers"]) if mode == "range" else None,
            formats=list(s["formats"]), unload_between_stages=bool(s["unload_between_stages"]),
        )
        return cfg.to_dict()

    def start(self) -> None:
        if self.proc is not None or self._spk_proc is not None:
            return
        self._collect_settings()
        if not self.settings["formats"]:
            QMessageBox.warning(self, APP_NAME, "Choose at least one output format.")
            return
        out = Path(self.settings["output_dir"])
        try:
            out.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            QMessageBox.warning(self, APP_NAME, f"The output folder cannot be created:\n{out}\n\n{exc}")
            return
        if not shutil.which("ffmpeg"):
            QMessageBox.critical(self, APP_NAME, "FFmpeg was not found on this computer, so recordings cannot be "
                                 "decoded. Run Tools > Check installation for details.")
            return
        missing = [j for j in self.jobs if j.status in ("Queued", "Failed", "Cancelled") and not j.path.is_file()]
        for j in missing:
            j.status, j.error = "Failed", "The file no longer exists."
        self.batch = [j for j in self.jobs if j.status in ("Queued", "Failed", "Cancelled") and j not in missing]
        if not self.batch:
            self._refresh_table()
            return
        save_settings(self.settings)
        for j in self.batch:
            j.status, j.progress, j.error, j.detail = "Queued", 0.0, None, ""
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        job_file = CONFIG_DIR / "current_batch.json"
        job_file.write_text(json.dumps({"jobs": [self._job_config(j) for j in self.batch]}, indent=1),
                            encoding="utf-8")

        self.cancelled = False
        self.first_job_in_worker = True
        self.batch_started = time.time()
        self.current = None
        self._stdout_buf = b""
        self._stderr_tail = []
        self.proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUTF8", "1")
        self.proc.setProcessEnvironment(env)
        self.proc.setWorkingDirectory(str(ROOT))
        self.proc.setProgram(venv_python())
        self.proc.setArguments(["-m", "app.runner", str(job_file)])
        self.proc.readyReadStandardOutput.connect(self._on_stdout)
        self.proc.readyReadStandardError.connect(self._on_stderr)
        self.proc.finished.connect(self._on_proc_finished)
        self.proc.errorOccurred.connect(self._on_proc_error)
        self.log(f"Starting {len(self.batch)} file(s): {self.settings['model']}, {self.settings['device']}, "
                 f"{self.settings['compute_type']}, batch {self.settings['batch_size']}.")
        self.lbl_stage.setText("Starting worker...")
        self.proc.start()
        self._refresh_table()
        self._refresh_buttons()

    def cancel(self) -> None:
        if self.proc is None:
            return
        if QMessageBox.question(self, APP_NAME, "Stop the current transcription? Finished files are kept.") \
                != QMessageBox.Yes:
            return
        self.cancelled = True
        self.log("Cancelling...")
        self.proc.kill()

    def _on_stdout(self) -> None:
        if self.proc is None:
            return
        self._stdout_buf += bytes(self.proc.readAllStandardOutput())
        while b"\n" in self._stdout_buf:
            line, self._stdout_buf = self._stdout_buf.split(b"\n", 1)
            text = line.decode("utf-8", "replace").strip()
            if text.startswith("@@EVENT "):
                try:
                    self._handle_event(json.loads(text[8:]))
                except Exception:
                    self.log("Could not read a worker message: " + traceback.format_exc(limit=2))

    def _on_stderr(self) -> None:
        if self.proc is None:
            return
        text = bytes(self.proc.readAllStandardError()).decode("utf-8", "replace")
        for line in text.splitlines():
            line = line.rstrip()
            if line and "%|" not in line:           # skip download progress bars
                self._stderr_tail = (self._stderr_tail + [line])[-40:]

    def _handle_event(self, ev: dict) -> None:
        kind = ev.get("event")
        index = ev.get("index", 0)
        job = self.batch[index] if 0 <= index < len(self.batch) else None
        if kind == "job" and job:
            self.current = job
            job.status = "Working"
            job.out_dir = Path(ev.get("out_dir", "")) if ev.get("out_dir") else None
            self.stages_finished = {}
            self.stage, self.stage_pct, self.stage_started = "startup", 0.0, time.time()
            self._preview_job = job
            self.txt_view.setPlainText("")
            self.doc_job = None
            self.tabs.setCurrentIndex(0)
            self.log(f"--- {job.path.name}" + ("  (models cached: running offline)" if ev.get("offline") else ""))
        elif kind == "audio" and job:
            job.duration = ev["duration_sec"]
        elif kind == "stage" and job:
            if ev["status"] == "start":
                self.stage, self.stage_pct, self.stage_started = ev["stage"], 0.0, time.time()
            else:
                self.stages_finished[ev["stage"]] = ev.get("seconds", 0.0)
                self.log(f"{STAGE_LABELS.get(ev['stage'], ev['stage'])}: {ev.get('seconds', 0):.1f}s")
                if ev["stage"] == "startup":
                    self.first_job_in_worker = False
        elif kind == "progress":
            if ev.get("stage") == self.stage:
                self.stage_pct = float(ev["pct"])
        elif kind == "preview" and job is self.current:
            # live text as each 30-second section is recognised (replaced by the final transcript)
            self.txt_view.appendPlainText(f"[{clock(ev.get('start'))}]  {ev.get('text', '')}\n")
        elif kind == "log":
            self.log(ev["message"])
        elif kind == "warning":
            self.log("WARNING: " + ev["message"])
        elif kind == "recovery":
            self.log(f"RECOVERED from GPU {ev['reason']}: {ev['action']}")
        elif kind == "done" and job:
            self._job_done(job, ev)
        elif kind == "error" and job:
            job.status, job.error = "Failed", ev.get("error", "Unknown error")
            self.log("FAILED: " + job.error)
            self.log("Diagnostic log: " + ev.get("log", ""))
            self.tabs.setCurrentWidget(self.log_view)
        self._refresh_table()
        self._update_progress()

    def _job_done(self, job: Job, ev: dict) -> None:
        job.progress = 100.0
        job.json_path = Path(ev["json"]) if ev.get("json") else None
        job.out_dir = Path(ev["out_dir"])
        job.status = "Done (no speaker labels)" if ev.get("diarize_error") else "Done"
        stats = ev.get("stats", {})
        dur = stats.get("audio_duration_sec") or 0
        secs = stats.get("stage_seconds", {})
        gpu = stats.get("gpu", {}).get("stages", {}).get("overall", {})
        job.detail = (f"{clock(stats.get('wall_time_sec'))} for {clock(dur)} of audio "
                      f"({stats.get('speed_x_realtime')}x real time)")
        self.log(f"Finished in {clock(stats.get('wall_time_sec'))} - {stats.get('speed_x_realtime')}x real time, "
                 f"peak VRAM {gpu.get('peak_vram_mb', '?')} MiB, peak GPU {gpu.get('peak_util_pct', '?')}%.")
        for rec in stats.get("recoveries", []):
            self.log(f"  (auto-recovery: {rec.get('stage')} - {rec.get('action')})")
        # learn this machine's speed for better time estimates
        eff = stats.get("effective_settings", {})
        if dur >= 20 and not stats.get("recoveries"):
            key = f"{self.settings['model']}|{eff.get('device', self.settings['device'])}"
            rates = self.settings.setdefault("stage_rates", {}).setdefault(key, {})
            passes = max(1, int(eff.get("transcribe_passes", 1)))
            for stage in ("transcribe", "align", "diarize"):
                if secs.get(stage):
                    # transcription speed is stored per pass, so the estimate stays right
                    # whether or not the completeness check (second pass) is on
                    new = secs[stage] / dur / (passes if stage == "transcribe" else 1)
                    rates[stage] = round(0.5 * rates[stage] + 0.5 * new, 5) if stage in rates else round(new, 5)
            save_settings(self.settings)
        self._show_result(job)

    def _on_proc_error(self, _error) -> None:
        if self.proc is not None and self.proc.state() == QProcess.NotRunning and not self.cancelled:
            self.log("The worker process could not be started: " + self.proc.errorString())

    def _on_proc_finished(self, code: int, _status) -> None:
        proc, self.proc = self.proc, None
        if proc is not None:
            proc.deleteLater()
        for job in self.batch:
            if job.status == "Working":
                if self.cancelled:
                    job.status = "Cancelled"
                else:
                    job.status = "Failed"
                    job.error = "The worker stopped unexpectedly. See the Activity log tab."
                    self.log("Worker exited unexpectedly (code %s). Last output:" % code)
                    for line in self._stderr_tail[-12:]:
                        self.log("    " + line)
                    self.tabs.setCurrentWidget(self.log_view)
        done = sum(1 for j in self.batch if j.status.startswith("Done"))
        failed = sum(1 for j in self.batch if j.status == "Failed")
        elapsed = time.time() - self.batch_started
        self.log(f"Batch finished: {done} done, {failed} failed, total time {clock(elapsed)}.")
        self.lbl_stage.setText("Cancelled" if self.cancelled else
                               f"Finished - {done} file(s) done" + (f", {failed} failed" if failed else ""))
        self.lbl_time.setText(f"Elapsed {clock(elapsed)}   |   Remaining 00:00")
        if not self.cancelled:
            self.bar_file.setValue(1000)
            self.bar_batch.setValue(1000)
        self.current = None
        self.stage = None
        self._refresh_table()
        self._refresh_buttons()
        if done and not self.cancelled and self.settings.get("open_folder_when_done"):
            self._open_path(Path(self.settings["output_dir"]))
        if callable(self.on_batch_finished):
            self.on_batch_finished(done, failed)

    # ------------------------------------------------------------------ progress + ETA

    def _rates(self) -> dict:
        device = self.settings.get("device", "cuda")
        base = dict(DEFAULT_RATES if device == "cuda" else CPU_RATES)
        base.update(self.settings.get("stage_rates", {}).get(f"{self.settings['model']}|{device}", {}))
        return base

    def _estimates(self, job: Job, first: bool) -> dict:
        dur = job.duration or 600.0
        rates = self._rates()
        s = self.settings
        # the completeness check adds a second transcription pass whenever a prompt is in use
        passes = 2 if s.get("verify", True) and (s.get("verbatim") or s.get("vocabulary", "").strip()) else 1
        est = {"startup": STARTUP_SEC if first else 0.5, "load_audio": 0.5 + dur * 0.0006,
               "transcribe": 6 + dur * rates["transcribe"] * passes, "align": 2 + dur * rates["align"]}
        if self.settings.get("diarize"):
            est["diarize"] = 3 + dur * rates["diarize"]
        est["export"] = 1.0
        return est

    @staticmethod
    def _stage_split(est: dict, finished: dict, stage: Optional[str], stage_pct: float,
                     elapsed_stage: float) -> tuple[float, float]:
        """How much of the estimated work (`est`: seconds per stage) is done, and the seconds left."""
        done_part, remaining = 0.0, 0.0
        for name, seconds in est.items():
            if name in finished:
                done_part += seconds
            elif name == stage:
                if stage_pct >= 3:
                    frac = stage_pct / 100.0
                    left = elapsed_stage * (1 - frac) / frac
                else:
                    frac = min(elapsed_stage / max(seconds, 0.1), 0.95)
                    left = max(seconds - elapsed_stage, seconds * 0.05)
                done_part += seconds * frac
                remaining += left
            else:
                remaining += seconds
        return done_part, remaining

    def _update_progress(self) -> None:
        job = self.current
        if self.proc is None or job is None or job.status != "Working":
            return
        est = self._estimates(job, self.first_job_in_worker or "startup" in self.stages_finished
                              and self.stages_finished["startup"] > 3)
        total = sum(est.values())
        done_part, remaining = self._stage_split(est, self.stages_finished, self.stage, self.stage_pct,
                                                 time.time() - self.stage_started)
        job.progress = min(99.0, 100.0 * done_part / total) if total else 0.0
        self.bar_file.setValue(int(job.progress * 10))
        label = STAGE_LABELS.get(self.stage or "", "Working")
        pct = f"  {self.stage_pct:.0f}%" if self.stage in ("transcribe", "align", "diarize") and self.stage_pct else ""
        self.lbl_stage.setText(f"{job.path.name}  -  {label}{pct}")

        idx = self.batch.index(job) if job in self.batch else 0
        later = self.batch[idx + 1:]
        remaining += sum(sum(self._estimates(j, False).values()) for j in later)
        finished_weight = sum((j.duration or 600.0) for j in self.batch[:idx])
        all_weight = sum((j.duration or 600.0) for j in self.batch) or 1.0
        overall = (finished_weight + (job.duration or 600.0) * job.progress / 100.0) / all_weight
        self.bar_batch.setValue(int(overall * 1000))
        self.lbl_batch.setText(f"File {idx + 1} of {len(self.batch)}")
        self.lbl_time.setText(f"Elapsed {clock(time.time() - self.batch_started)}   |   "
                              f"Remaining about {clock(remaining)}")
        row = self.jobs.index(job) if job in self.jobs else -1
        if row >= 0 and self.table.item(row, 3):
            self.table.item(row, 3).setText(f"{job.progress:.0f}%")

    def _tick(self) -> None:
        if self.proc is not None:
            self._update_progress()
        elif self._spk_proc is not None:
            self._show_detecting()
        elif self._update_pending is not None:
            self._offer_update()
        self._update_chips()
        self._sys_tick += 1
        if self._sys_tick % 2 == 0:          # once a second
            snap = self.sysmon.sample()
            if snap:
                if snap["cpu_pct"] is not None:
                    self.bar_cpu.setValue(int(round(snap["cpu_pct"])))
                self.bar_ram.setValue(int(100 * snap["ram_used_gb"] / snap["ram_total_gb"]))
                self.bar_ram.setFormat(f"Memory {snap['ram_used_gb']:.1f} / {snap['ram_total_gb']:.0f} GB")

    def _update_chips(self) -> None:
        if self._spk_proc is not None:       # speakers only: the words are not transcribed or aligned again
            ctx = self._spk_ctx
            for key, chip in self.stage_chips.items():
                label, stage = chip.property("stage_label"), {"export": "relabel"}.get(key, key)
                if key in ("transcribe", "align"):
                    chip.setText(f"{label}: kept as it is")
                elif stage in ctx["finished"]:
                    chip.setText(f"{label}: done in {clock(ctx['finished'][stage])}")
                elif ctx.get("stage") == stage:
                    pct = f" {ctx['pct']:.0f}%" if stage == "diarize" and ctx.get("pct") else ""
                    chip.setText(f"{label}:{pct}  {clock(time.time() - ctx['stage_t0'])} so far")
                else:
                    chip.setText(f"{label}: waiting")
            return
        running = self.proc is not None and self.current is not None and self.current.status == "Working"
        for key, chip in self.stage_chips.items():
            label = chip.property("stage_label")
            if key in self.stages_finished:
                chip.setText(f"{label}: done in {clock(self.stages_finished[key])}")
            elif running and self.stage == key:
                pct = f" {self.stage_pct:.0f}%" if key != "export" and self.stage_pct else ""
                chip.setText(f"{label}:{pct}  {clock(time.time() - self.stage_started)} so far")
            elif running and key == "diarize" and not self.settings.get("diarize"):
                chip.setText(f"{label}: off")
            elif running or not self.stages_finished:
                chip.setText(f"{label}: waiting")

    # ------------------------------------------------------------------ editor + theme

    def open_in_editor(self) -> None:
        path = self._output_path("json")
        if path:
            self._launch_editor(path)

    def open_editor_dialog(self) -> None:
        start = self.settings.get("output_dir") or str(OUTPUT_DIR)
        path, _ = QFileDialog.getOpenFileName(self, "Open project, transcript or WhisperX JSON result", start,
                                              "Projects and transcripts (*.ltproj *.json)")
        if path:
            self._launch_editor(Path(path))

    def _launch_editor(self, path: Path):
        from .editor import open_editor

        window = open_editor(Path(path), QSS, self._theme_changed, self)
        if window is not None:
            self._editors = [w for w in getattr(self, "_editors", []) if w.isVisible()] + [window]
            window.show()
        return window

    def _theme_changed(self, name: str) -> None:
        self.settings["theme"] = name
        self.act_dark.setChecked(theme.is_dark(name))
        for w in getattr(self, "_editors", []):
            if w.isVisible() and w.theme_name != name:
                w.apply_theme(name)

    def toggle_theme(self) -> None:
        name = "light" if theme.is_dark(self.settings.get("theme", "light")) else "dark"
        self.settings["theme"] = name
        save_settings(self.settings)
        theme.apply(QApplication.instance(), QSS, name)
        self._theme_changed(name)

    # ------------------------------------------------------------------ GPU monitor

    def _start_gpu_monitor(self) -> None:
        exe = shutil.which("nvidia-smi")
        if not exe:
            self.lbl_gpu.setText("No NVIDIA GPU detected - processing will use the CPU.")
            return
        self.gpu_proc = QProcess(self)
        self.gpu_proc.setProgram(exe)
        self.gpu_proc.setArguments(["--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                                    "--format=csv,noheader,nounits", "-l", "1"])
        self.gpu_proc.readyReadStandardOutput.connect(self._on_gpu)
        self.gpu_proc.start()

    def _on_gpu(self) -> None:
        if self.gpu_proc is None:
            return
        # a reading can arrive in pieces: use complete lines only, and keep the rest for the next time
        *lines, self._gpu_buf = (self._gpu_buf + bytes(self.gpu_proc.readAllStandardOutput())).split(b"\n")
        if not lines:
            return
        parts = [p.strip() for p in lines[-1].decode("utf-8", "replace").split(",")]
        if len(parts) < 5:
            return
        try:
            util, used, total, temp = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        except ValueError:
            return
        self.lbl_gpu.setText(f"{parts[0].replace('NVIDIA GeForce ', '')}  {temp:.0f}\N{DEGREE SIGN}C")
        self.bar_util.setValue(int(util))
        self.bar_vram.setValue(int(100 * used / total) if total else 0)
        self.bar_vram.setFormat(f"VRAM {used / 1024:.1f} / {total / 1024:.1f} GB")

    # ------------------------------------------------------------------ results

    def _on_row_selected(self) -> None:
        row = self.table.currentRow()
        if 0 <= row < len(self.jobs):
            job = self.jobs[row]
            if job.json_path and job.json_path.exists() and job is not self.doc_job:
                self._show_result(job, switch_tab=False)
            elif job.status == "Failed" and job.error:
                self.banner.setText(job.error)
                self.banner.setVisible(True)

    def _show_result(self, job: Job, switch_tab: bool = True) -> None:
        try:
            self.doc = json.loads(job.json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            self.log(f"Could not open {job.json_path}: {exc}")
            return
        self.doc_job = job
        from .exporters import to_txt

        self.txt_view.setPlainText(to_txt(self.doc))
        if self.doc.get("diarize_error"):
            self.banner.setText("Speaker labels are missing because the diarization model could not be loaded. "
                                "Use Tools > Hugging Face sign-in, then click Re-detect speakers on the Speakers "
                                "tab - nothing has to be transcribed again.")
            self.banner.setVisible(True)
        else:
            self.banner.setVisible(False)
        self._fill_speakers()
        self._refresh_buttons()
        if switch_tab:
            unnamed = any(not s.get("name") for s in self.doc.get("speakers", {}).values())
            self.tabs.setCurrentIndex(1 if (self.doc.get("speaker_order") and unnamed) else 0)

    def _fill_speakers(self) -> None:
        self._name_edits = {}
        doc = self.doc or {}
        order = doc.get("speaker_order", [])
        self.spk_table.setRowCount(len(order))
        for r, label in enumerate(order):
            info = doc["speakers"][label]
            item = QTableWidgetItem(f"{info.get('display', label)}  ({label})")
            item.setFlags(Qt.ItemIsEnabled)
            self.spk_table.setItem(r, 0, item)
            edit = QLineEdit(info.get("name") or "")
            edit.setPlaceholderText("Type a name, e.g. Alex")
            edit.returnPressed.connect(self.apply_names)
            self._name_edits[label] = edit
            self.spk_table.setCellWidget(r, 1, edit)
            t = QTableWidgetItem(f"{clock(info.get('talk_time_sec'))}  -  {info.get('word_count', 0)} words")
            t.setFlags(Qt.ItemIsEnabled)
            self.spk_table.setItem(r, 2, t)
            holder = QWidget()
            hl = QHBoxLayout(holder)
            hl.setContentsMargins(4, 2, 4, 2)
            for n, sample in enumerate(info.get("samples", []), 1):
                b = QPushButton(f"Play {n}")
                b.setObjectName("play")
                b.clicked.connect(lambda _=False, lab=label, smp=sample: self.play_sample(lab, smp))
                hl.addWidget(b)
            if not info.get("samples"):
                hl.addWidget(QLabel("no clips"))
            hl.addStretch(1)
            self.spk_table.setCellWidget(r, 3, holder)
        self.spk_table.resizeRowsToContents()
        self.lbl_playing.setText("" if order else "This transcript has no speaker labels.")
        if self._spk_proc is None:
            self._show_detect_hint()

    def _show_detect_hint(self) -> None:
        """Under the speaker table: how this transcript's speakers were counted."""
        from .project import detection_mode

        doc = self.doc or {}
        order = doc.get("speaker_order", [])
        _mode, how = detection_mode(doc.get("settings"))
        if not doc:
            self.lbl_detect.setText("")
        elif order:
            self.lbl_detect.setText(
                f"{len(order)} speaker{'s' if len(order) != 1 else ''}" + (f", {how}" if how else "")
                + ". Not right? Re-detect speakers listens again - nothing is transcribed again.")
        else:
            self.lbl_detect.setText("Re-detect speakers can add the labels without transcribing again.")

    def play_sample(self, label: str, sample: dict) -> None:
        if not self.doc_job or not self.doc_job.out_dir:
            return
        path = self.doc_job.out_dir / sample["file"]
        if not path.exists():
            self.lbl_playing.setText(f"Sample file is missing: {path}")
            return
        try:
            import winsound

            winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
            self.lbl_playing.setText(f"Playing {label} at {clock(sample.get('start'))}:  \"{sample.get('text', '')}\"")
        except Exception as exc:
            self.lbl_playing.setText(f"Could not play the sample ({exc}). Opening it in your media player instead.")
            self._open_path(path)

    def stop_playback(self) -> None:
        try:
            import winsound

            winsound.PlaySound(None, winsound.SND_PURGE)
        except Exception:
            pass
        self.lbl_playing.setText("")

    def apply_names(self) -> None:
        if not self.doc_job or not self.doc_job.json_path:
            return
        names = {label: edit.text().strip() for label, edit in self._name_edits.items()}
        given = [n for n in names.values() if n]
        if len(set(n.lower() for n in given)) != len(given):
            QMessageBox.warning(self, APP_NAME, "Two speakers have the same name. Give each speaker a different name.")
            return
        try:
            from .runner import rename_speakers

            rename_speakers(self.doc_job.json_path, names)
        except Exception as exc:
            QMessageBox.critical(self, APP_NAME, f"Could not rewrite the transcript files:\n{exc}")
            return
        self.log("Speaker names applied: " + ", ".join(f"{k} = {v or '(cleared)'}" for k, v in names.items()))
        self._show_result(self.doc_job, switch_tab=False)
        self.tabs.setCurrentIndex(0)

    # ------------------------------------------------------------------ re-detect speakers

    def _redetect_clicked(self) -> None:
        if self._spk_proc is not None:
            self.cancel_redetect()
        else:
            self.redetect_speakers()

    def _editor_for(self, project: Path):
        for window in getattr(self, "_editors", []):
            if window.isVisible() and Path(window.project.path) == Path(project):
                return window
        return None

    def redetect_speakers(self, options: Optional[dict] = None) -> bool:
        """Detect the speakers of the transcript on screen again (in the worker process), re-label
        its words and rewrite its files and speaker clips. Nothing is transcribed again, and it all
        happens here: the Progress panel follows it and the Speakers tab shows the new speakers.
        A transcript that also has corrections made in the editor gets the same speakers there.
        `options` (num/min/max_speakers) skips every dialog - used by the tests."""
        job = self.doc_job
        if self.doc is None or job is None or not job.json_path or self.proc is not None \
                or self._spk_proc is not None:
            return False
        ask = options is None
        self.last_redetect = None
        # Once a transcript has been opened in the editor, its corrections live in a project file
        # of their own. It gets the same detection when this one finishes (see _relabel_project).
        project = job.json_path.with_suffix(".ltproj")
        editor = self._editor_for(project) if project.exists() else None
        if editor is not None and editor.busy():
            self.last_redetect = {"ok": False, "error": "The editor is working on this transcript."}
            if ask:
                QMessageBox.information(self, APP_NAME, "The editor is working on this transcript right now. "
                                                        "Wait for that to finish, then try again.")
            return False
        source = Path(self.doc.get("source", {}).get("path") or job.path)
        if not source.is_file() or source.suffix.lower() == ".json":
            if not ask:
                self.last_redetect = {"ok": False, "error": f"The recording was not found: {source}"}
                return False
            QMessageBox.information(self, APP_NAME, "Speakers are detected from the recording, and it is no longer "
                                    f"at:\n{source}\n\nShow where it is now.")
            picked, _ = QFileDialog.getOpenFileName(self, "Find the recording", str(job.out_dir or ""))
            if not picked:
                return False
            source = Path(picked)
        if ask:
            from .editor import SpeakersDialog

            dlg = SpeakersDialog(self, len(self.doc.get("speaker_order", [])), self.doc.get("settings"),
                                 in_editor=False,
                                 corrections="open" if editor is not None else "saved" if project.exists() else "")
            if dlg.exec() != QDialog.Accepted:
                return False
            options = dlg.options()
        options = {k: options.get(k) for k in ("num_speakers", "min_speakers", "max_speakers")}
        # names typed in the table but not applied yet would be lost when the table is rebuilt
        names = {label: edit.text().strip() for label, edit in self._name_edits.items()}
        saved = {label: (info.get("name") or "") for label, info in self.doc.get("speakers", {}).items()}
        given = [n.lower() for n in names.values() if n]
        if any(names[k] != saved.get(k, "") for k in names) and len(set(given)) == len(given):
            try:
                from .runner import rename_speakers

                rename_speakers(job.json_path, names)
            except Exception as exc:
                self.last_redetect = {"ok": False, "error": str(exc)}
                if ask:
                    QMessageBox.warning(self, APP_NAME, f"Could not rewrite the transcript files:\n{exc}")
                return False
        self.stop_playback()                 # a clip that is playing cannot be replaced
        s = self.settings
        work = Path(tempfile.mkdtemp(prefix="lt_speakers_"))
        cfg = JobConfig(
            input_path=str(source), output_dir=str(work), model=s["model"],
            language=self.doc.get("language") or s.get("language"), device=s["device"],
            compute_type=s["compute_type"], align=False, diarize=True, make_samples=False, formats=["json"],
            **options)
        job_file = work / "job.json"
        job_file.write_text(json.dumps({"mode": "diarize", "job": cfg.to_dict(), "result": str(work / "speakers.json"),
                                        "apply_to": str(job.json_path)}), encoding="utf-8")
        length = job.duration or self.doc.get("source", {}).get("duration_sec") or 600.0
        self._spk_ctx = {"work": work, "t0": time.time(), "options": options, "job": job, "quiet": not ask,
                         "stage": "starting", "stage_t0": time.time(), "pct": None, "finished": {}, "tail": [],
                         "status": job.status, "progress": job.progress,
                         "est": {"startup": STARTUP_SEC, "load_audio": 0.5 + length * 0.0006,
                                 "diarize": 3 + length * self._rates()["diarize"], "relabel": 2 + length * 0.003}}
        self._spk_buf = b""
        proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        for key, value in (("PYTHONUNBUFFERED", "1"), ("PYTHONIOENCODING", "utf-8"), ("PYTHONUTF8", "1")):
            env.insert(key, value)
        proc.setProcessEnvironment(env)
        proc.setWorkingDirectory(str(ROOT))
        proc.setProgram(venv_python())
        proc.setArguments(["-m", "app.runner", str(job_file)])
        proc.readyReadStandardOutput.connect(self._spk_output)
        proc.readyReadStandardError.connect(self._spk_stderr)
        proc.finished.connect(self._spk_finished)
        self._spk_proc = proc
        how = (f"exactly {options['num_speakers']}" if options["num_speakers"] else
               f"between {options['min_speakers'] or 1} and {options['max_speakers'] or 'any'}"
               if (options["min_speakers"] or options["max_speakers"]) else "counted automatically")
        self.log(f"--- {job.path.name}: detecting speakers again ({how})")
        job.status, job.progress = DETECTING, 0.0
        self.stages_finished = {}
        self.bar_detect.setValue(0)
        self.bar_detect.setVisible(True)
        self._refresh_table()
        self._show_detecting()
        self._update_chips()
        self._refresh_buttons()
        proc.start()
        return True

    def cancel_redetect(self) -> None:
        if self._spk_proc is None:
            return
        if self._spk_ctx.get("stage") == "relabel":      # files are being rewritten: let it finish
            self.lbl_detect.setText("Almost done: the transcript files are being rewritten.")
            return
        self._spk_ctx["cancelled"] = True
        self._spk_proc.kill()

    def _show_detecting(self) -> None:
        """Progress of the running re-detection: in the Progress panel and the file list, the way
        a transcription shows it, and on the Speakers tab where it was started."""
        ctx = self._spk_ctx
        job, stage, now = ctx["job"], ctx.get("stage", "starting"), time.time()
        pct = (ctx.get("pct") or 0.0) if stage == "diarize" else 0.0
        done_part, remaining = self._stage_split(ctx["est"], ctx["finished"], stage, pct, now - ctx["stage_t0"])
        job.progress = min(99.0, 100.0 * done_part / sum(ctx["est"].values()))
        what = DETECT_LABELS.get(stage, stage).lower() + (f" {pct:.0f}%" if pct else "")
        self.lbl_stage.setText(f"{job.path.name}  -  Detecting speakers again: {what}")
        for bar in (self.bar_file, self.bar_batch, self.bar_detect):
            bar.setValue(int(job.progress * 10))
        self.lbl_batch.setText("Speakers only - nothing is transcribed again")
        self.lbl_time.setText(f"Elapsed {clock(now - ctx['t0'])}   |   Remaining about {clock(remaining)}")
        row = self.jobs.index(job) if job in self.jobs else -1
        if row >= 0 and self.table.item(row, 3):
            self.table.item(row, 3).setText(f"{job.progress:.0f}%")
        self.lbl_detect.setText(f"Detecting speakers again in {job.path.name}: {what}  -  "
                                f"{clock(now - ctx['t0'])} so far, about {clock(remaining)} left."
                                + (" The speakers above are replaced when it finishes."
                                   if self.doc_job is job else ""))

    def _spk_stderr(self) -> None:
        if self._spk_proc is None:
            return
        text = bytes(self._spk_proc.readAllStandardError()).decode("utf-8", "replace")
        tail = self._spk_ctx.setdefault("tail", [])
        tail.extend(line for line in text.splitlines() if line.strip())
        del tail[:-40]

    def _spk_output(self) -> None:
        if self._spk_proc is None:
            return
        self._spk_buf += bytes(self._spk_proc.readAllStandardOutput())
        *lines, self._spk_buf = self._spk_buf.split(b"\n")
        ctx = self._spk_ctx
        for raw in lines:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("@@EVENT "):
                continue
            try:
                ev = json.loads(line[8:])
            except ValueError:
                continue
            kind = ev.get("event")
            if kind == "stage" and ev.get("status") == "start":
                ctx["stage"], ctx["pct"], ctx["stage_t0"] = ev.get("stage"), None, time.time()
            elif kind == "stage":
                ctx["finished"][ev.get("stage")] = ev.get("seconds", 0.0)
                self.log(f"{DETECT_LABELS.get(ev.get('stage'), ev.get('stage'))}: {ev.get('seconds', 0):.1f}s")
            elif kind == "progress" and ev.get("stage") == "diarize":
                ctx["pct"] = float(ev.get("pct", 0))
            elif kind == "log":
                self.log(ev.get("message", ""))
            elif kind == "warning":
                self.log("WARNING: " + ev.get("message", ""))
            elif kind == "done":
                ctx["result"] = ev
            elif kind == "error":
                ctx["error"], ctx["log"] = ev.get("error", "unknown error"), ev.get("log", "")
        self._show_detecting()
        self._update_chips()

    def _relabel_project(self, ctx: dict) -> dict:
        """The editor's copy of the transcript gets the detection that was just applied to the
        transcript files: through its window when that is open (so Ctrl+Z works there), in its
        project file otherwise. Returns {} when the transcript has no editor project."""
        project = ctx["job"].json_path.with_suffix(".ltproj")
        if not project.exists():
            return {}
        try:
            detected = json.loads((ctx["work"] / "speakers.json").read_text(encoding="utf-8"))
            window = self._editor_for(project)
            if window is not None:
                window.apply_detection(detected, ctx["options"], time.time() - ctx["t0"])
                return {"project": "editor", "note": "The editor shows the new speakers too; Ctrl+Z there brings "
                                                     "the previous ones back."}
            from .runner import redetect_project

            done = redetect_project(project, detected, ctx["options"])
            return {"project": "saved", "backup": done["backup"],
                    "note": "The corrections made in the editor got the new speakers too; the editor's copy as "
                            f"it was is kept as {Path(done['backup']).name}."}
        except Exception as exc:
            return {"project": "failed", "note": "The editor's copy of this transcript could not be updated and "
                                                 f"still has the previous speakers ({exc})."}

    def _spk_finished(self, code: int, _status) -> None:
        self._spk_output()
        self._spk_stderr()
        ctx, proc = self._spk_ctx, self._spk_proc
        self._spk_proc = None
        if proc is not None:
            proc.deleteLater()
        self.bar_detect.setVisible(False)
        job, secs, res = ctx["job"], time.time() - ctx["t0"], ctx.get("result")
        on_screen = self.doc_job is job
        job.status, job.progress = ctx["status"], ctx["progress"]
        self.stages_finished = {}
        self.lbl_time.setText(f"Elapsed {clock(secs)}   |   Remaining --:--")
        for bar in (self.bar_file, self.bar_batch):
            bar.setValue(0)
        if res and res.get("transcript"):
            from .postprocess import speaker_check_text

            found, before = res.get("speakers_found", 0), res.get("speakers_before", 0)
            voices = speaker_check_text(res.get("speaker_check"))
            counted = f"{found} speaker{'s' if found != 1 else ''} (was {before})"
            message = f"Speakers detected again: {counted} in {secs:.0f} s" + (f"; {voices}" if voices else "") + "."
            also = self._relabel_project(ctx)
            self.last_redetect = {"ok": True, "before": before, "speakers": found, "seconds": secs,
                                  "project": also.get("project"), "backup": also.get("backup")}
            self.log(message)
            if also:
                self.log(also["note"])
            if job.status.startswith("Done"):            # "Done (no speaker labels)" has them now
                job.status, job.progress = "Done", 100.0
            job.detail =f"Speakers detected again in {clock(secs)}: {counted}"
            self.stages_finished = {"diarize": ctx["finished"].get("diarize", 0.0),
                                    "export": ctx["finished"].get("relabel", 0.0)}
            self.lbl_stage.setText(f"Finished - speakers detected again: {counted}")
            self.lbl_time.setText(f"Elapsed {clock(secs)}   |   Remaining 00:00")
            for bar in (self.bar_file, self.bar_batch):
                bar.setValue(1000)
            if on_screen:
                self._show_result(job, switch_tab=False)
                self.tabs.setCurrentIndex(1)
            message += " Play a clip for each speaker to check who is who." + (" " + also["note"] if also else "")
        elif ctx.get("cancelled"):
            message = "Speaker detection cancelled. The transcript was not changed."
            self.last_redetect = {"ok": False, "cancelled": True}
            self.lbl_stage.setText("Cancelled")
            self.log(message)
        else:
            self.lbl_stage.setText("Speakers could not be detected again")
            error = ctx.get("error")
            if not error:
                error = "The worker stopped unexpectedly. See the Activity log tab."
                self.log("Worker exited unexpectedly (code %s). Last output:" % code)
                for line in ctx.get("tail", [])[-12:]:
                    self.log("    " + line)
            message = "Speakers could not be detected again: " + error
            self.last_redetect = {"ok": False, "error": error}
            self.log(message)
            if ctx.get("log"):
                self.log("Diagnostic log: " + ctx["log"])
            if not ctx.get("quiet"):
                QMessageBox.warning(self, APP_NAME, f"Speakers could not be detected again:\n\n{error}\n\n"
                                                    "The transcript was not changed.")
        shutil.rmtree(ctx.get("work", ""), ignore_errors=True)
        if on_screen or self.doc_job is None:
            self.lbl_detect.setText(message)
        else:                                # another transcript is on screen now: say what is true of it
            self._show_detect_hint()
        self._refresh_table()
        self._refresh_buttons()
        self._update_chips()

    def _output_path(self, fmt: str) -> Optional[Path]:
        if not self.doc_job or not self.doc_job.json_path:
            return None
        p = self.doc_job.json_path.with_suffix("." + fmt)
        return p if p.exists() else None

    def open_output(self, fmt: str) -> None:
        p = self._output_path(fmt)
        if p:
            self._open_path(p)

    def export_transcript(self) -> None:
        """Write every format of the transcript on screen into a folder the user picks."""
        if not (self.doc and self.doc_job and self.doc_job.out_dir):
            return
        from .exporters import export_all

        folder = QFileDialog.getExistingDirectory(self, "Choose the folder to save the transcript files in",
                                                  str(self.doc_job.out_dir))
        if not folder:
            return
        stem = self.doc_job.json_path.stem if self.doc_job.json_path else Path(self.doc_job.out_dir).name
        try:
            written = export_all(self.doc, Path(folder), stem, ["txt", "md", "docx", "srt", "json"])
        except OSError as exc:
            QMessageBox.warning(self, APP_NAME, "Export failed. If one of the files is open in Word or another "
                                f"program, close it and try again.\n\n{exc}")
            return
        self._refresh_buttons()
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Information)
        box.setWindowTitle("Export finished")
        box.setText(f"{len(written)} file(s) saved in:\n{Path(folder)}")
        box.setInformativeText("\n".join(Path(x).name for x in written.values()))
        open_btn = box.addButton("Open folder", QMessageBox.ActionRole)
        box.addButton(QMessageBox.Ok)
        box.exec()
        if box.clickedButton() is open_btn:
            self._open_path(Path(folder))

    def open_result_folder(self) -> None:
        if self.doc_job and self.doc_job.out_dir:
            self._open_path(self.doc_job.out_dir)

    def open_existing(self) -> None:
        start = self.settings.get("output_dir") or str(OUTPUT_DIR)
        file, _ = QFileDialog.getOpenFileName(self, "Open a transcript", start, "Transcript JSON (*.json)")
        if not file:
            return
        try:
            doc = json.loads(Path(file).read_text(encoding="utf-8"))
            if not str(doc.get("schema", "")).startswith("local-transcriber/"):
                raise ValueError("This JSON file was not created by Local Transcriber.")
        except Exception as exc:
            QMessageBox.warning(self, APP_NAME, f"Cannot open this file:\n{exc}")
            return
        job = Job(Path(doc.get("source", {}).get("path") or file))
        job.duration = doc.get("source", {}).get("duration_sec")
        job.status, job.progress = "Done", 100.0
        job.json_path, job.out_dir = Path(file), Path(file).parent
        self.jobs.append(job)
        self._refresh_table()
        self.table.selectRow(len(self.jobs) - 1)
        self._show_result(job)

    # ------------------------------------------------------------------ tools

    def _open_path(self, path: Path) -> None:
        path = Path(path)
        if not path.exists():
            try:
                path.mkdir(parents=True, exist_ok=True)
            except OSError:
                return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def choose_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose where transcripts are saved",
                                                  self.ed_out.text() or str(OUTPUT_DIR))
        if folder:
            self.ed_out.setText(folder)
            self._on_setting_changed()

    def run_doctor(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Installation check")
        dlg.resize(760, 520)
        v = QVBoxLayout(dlg)
        view = QPlainTextEdit("Checking... (loading the AI libraries takes about 20 seconds)")
        view.setReadOnly(True)
        view.setFont(self.log_view.font())
        v.addWidget(view)
        box = QDialogButtonBox(QDialogButtonBox.Close)
        box.rejected.connect(dlg.reject)
        v.addWidget(box)
        proc = QProcess(dlg)
        proc.setWorkingDirectory(str(ROOT))
        proc.setProgram(venv_python())
        proc.setArguments(["-W", "ignore", "-X", "utf8", "-m", "app.cli", "doctor"])
        proc.setProcessChannelMode(QProcess.MergedChannels)
        proc.finished.connect(lambda *_: view.setPlainText(
            bytes(proc.readAllStandardOutput()).decode("utf-8", "replace").strip() or "No output."))
        proc.start()
        dlg.exec()
        if proc.state() != QProcess.NotRunning:
            proc.kill()

    def hf_login(self) -> None:
        hf = ROOT / ".venv" / "Scripts" / "hf.exe"
        text = ("Speaker labels use the free 'pyannote/speaker-diarization-community-1' model, which needs a "
                "one-time Hugging Face sign-in:\n\n"
                "1.  Sign in at huggingface.co and accept the conditions on the model page.\n"
                "2.  Create a 'Read' access token at huggingface.co/settings/tokens.\n"
                "3.  Click OK - a console window opens. Paste the token there and press Enter.\n\n"
                "The token is stored in your Windows user profile by the official Hugging Face tool. "
                "This app never reads, displays or logs it.")
        box = QMessageBox(QMessageBox.Information, "Hugging Face sign-in", text,
                          QMessageBox.Ok | QMessageBox.Cancel, self)
        open_btn = box.addButton("Open model page", QMessageBox.ActionRole)
        box.exec()
        if box.clickedButton() is open_btn:
            QDesktopServices.openUrl(QUrl("https://huggingface.co/pyannote/speaker-diarization-community-1"))
            return
        if box.result() != QMessageBox.Ok:
            return
        if not hf.exists():
            QMessageBox.warning(self, APP_NAME, f"The Hugging Face tool was not found:\n{hf}")
            return
        subprocess.Popen(["cmd.exe", "/k", str(hf), "auth", "login"],
                         creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0), cwd=str(ROOT))

    def about(self) -> None:
        QMessageBox.about(self, f"About {APP_NAME}",
                          f"<b>{APP_NAME} {__version__}</b><br><br>"
                          "Fully local transcription with speaker labels.<br>"
                          "WhisperX + faster-whisper (CTranslate2) + pyannote on your own GPU.<br><br>"
                          "Recordings never leave this computer.<br><br>"
                          f"Installed in {ROOT}")

    # ------------------------------------------------------------------ updates
    def start_update_check(self) -> None:
        """Look for a newer version on GitHub in the background (see updatecheck.py)."""
        self._updates = _UpdateBridge(self)
        self._updates.found.connect(self._on_update_found)
        self._updates.message.connect(self.log)
        self._checker = updatecheck.Checker(APP_NAME, str(ROOT), on_update=lambda _c, u: self._updates.found.emit(u),
                                            log=self._updates.message.emit)
        self._checker.start()

    def _on_update_found(self, update) -> None:
        self._update_pending = update
        if self.proc is not None or self._spk_proc is not None:
            self.log("A new version is on GitHub. You'll be asked about it when this transcription finishes.")

    def _offer_update(self) -> None:
        update, self._update_pending = self._update_pending, None
        deps = "requirements.lock.txt" in update.files
        box = QMessageBox(self)
        box.setWindowTitle(f"{APP_NAME} update")
        box.setIcon(QMessageBox.Information)
        box.setText(f"A new version of {APP_NAME} is on GitHub.")
        info = "\n".join(update.summary.splitlines()[:8])
        if deps:
            info += ("\n\nThis update also changes the AI libraries. Installing them opens a console window "
                     "and can take several minutes.")
        box.setInformativeText(info + "\n\nUpdating restarts the app.")
        now = box.addButton("Update now", QMessageBox.AcceptRole)
        box.addButton("Ignore (not recommended)", QMessageBox.RejectRole)
        box.setDefaultButton(now)
        box.exec()
        if box.clickedButton() is not now:
            self._checker.ignored = update.sha
            self.log("Update ignored for now. You'll be asked again next time the app starts.")
            return
        try:
            self._checker.apply(update)
        except updatecheck.UpdateError as e:
            QMessageBox.warning(self, APP_NAME, f"The update didn't install:\n\n{e}")
            return
        if deps:   # once this window has closed (it holds PySide6's files): install, then reopen
            bat = ROOT / "Local Transcriber.bat"
            cmd = (f'ping -n 4 127.0.0.1 >nul & "{venv_python()}" -m pip install -r requirements.lock.txt '
                   f'--extra-index-url https://download.pytorch.org/whl/cu128 && start "" "{bat}" || pause')
            subprocess.Popen(f'cmd /c "{cmd}"', cwd=str(ROOT), creationflags=subprocess.CREATE_NEW_CONSOLE)
        else:
            pyw = ROOT / ".venv" / "Scripts" / "pythonw.exe"
            updatecheck.restart_later([str(pyw if pyw.exists() else sys.executable), "-m", "app"], str(ROOT), delay=2)
        self.close()

    def log(self, message: str) -> None:
        self.log_view.appendPlainText(f"{time.strftime('%H:%M:%S')}  {message}")

    def closeEvent(self, event):  # noqa: N802
        if self.proc is not None:
            if QMessageBox.question(self, APP_NAME, "A transcription is still running. Stop it and exit?") \
                    != QMessageBox.Yes:
                event.ignore()
                return
            self.cancelled = True
            self.proc.kill()
            self.proc.waitForFinished(3000)
        if self._spk_proc is not None:
            if QMessageBox.question(self, APP_NAME, "Speakers are still being detected. Stop that and exit?") \
                    != QMessageBox.Yes:
                event.ignore()
                return
            self._spk_ctx["cancelled"], self._spk_ctx["quiet"] = True, True
            self._spk_proc.kill()
            self._spk_proc.waitForFinished(3000)
        self.stop_playback()
        if self.gpu_proc is not None:
            self.gpu_proc.kill()
            self.gpu_proc.waitForFinished(1000)
        self._collect_settings()
        self.settings["window_geometry"] = base64.b64encode(bytes(self.saveGeometry())).decode("ascii")
        save_settings(self.settings)
        event.accept()


def _light_palette() -> QPalette:
    """The stylesheet is a light design; pin the palette so Windows dark mode cannot half-apply."""
    p = QPalette()
    ink, soft = QColor("#1f232b"), QColor("#9aa0ab")
    for role, colour in (
        (QPalette.Window, "#f4f5f7"), (QPalette.Base, "#ffffff"), (QPalette.AlternateBase, "#f6f7f9"),
        (QPalette.Button, "#ffffff"), (QPalette.ToolTipBase, "#ffffff"), (QPalette.Highlight, "#2f6fed"),
        (QPalette.HighlightedText, "#ffffff"), (QPalette.Light, "#ffffff"), (QPalette.Midlight, "#e9ebf0"),
        (QPalette.Mid, "#c3c8d2"), (QPalette.Dark, "#9aa0ab"), (QPalette.Shadow, "#6b7080"),
        (QPalette.Link, "#2459c4"),
    ):
        p.setColor(role, QColor(colour))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText, QPalette.ToolTipText):
        p.setColor(role, ink)
        p.setColor(QPalette.Disabled, role, soft)
    p.setColor(QPalette.PlaceholderText, QColor("#8a909c"))
    return p


def _install_excepthook() -> None:
    def hook(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            with open(LOG_DIR / "gui-errors.log", "a", encoding="utf-8") as fh:
                fh.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')}\n{text}")
        except OSError:
            pass
        if QApplication.instance() is not None:
            QMessageBox.critical(None, APP_NAME, "Something unexpected went wrong. Details were saved to "
                                 f"{LOG_DIR / 'gui-errors.log'}\n\n{text[-900:]}")

    sys.excepthook = hook


def main(argv: Optional[list] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if sys.platform == "win32":
        try:    # give the taskbar our own icon instead of Python's
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("LocalTranscriber.App")
        except Exception:
            pass
    app = QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    app.setStyle("Fusion")
    font = QFont("Segoe UI")
    font.setPointSize(10)
    app.setFont(font)
    if "--theme" in argv:
        _s = load_settings()
        _s["theme"] = argv[argv.index("--theme") + 1]
        save_settings(_s)
    theme.apply(app, QSS, load_settings().get("theme", "light"))
    _install_excepthook()
    window = MainWindow()

    # ---- options used by the automated tests (see tests/)
    shot = argv[argv.index("--screenshot") + 1] if "--screenshot" in argv else None
    if "--open" in argv:
        path = Path(argv[argv.index("--open") + 1])
        job = Job(path)
        job.status, job.progress, job.json_path, job.out_dir = "Done", 100.0, path, path.parent
        window.jobs.append(job)
        window._refresh_table()
        window._show_result(job)
        if "--tab" in argv:
            window.tabs.setCurrentIndex(int(argv[argv.index("--tab") + 1]))
    files = [Path(a) for a in argv if not a.startswith("--") and Path(a).is_file() and a != shot
             and (argv.index(a) == 0 or argv[argv.index(a) - 1] not in ("--open", "--screenshot", "--tab", "--editor", "--theme"))]
    projects = [f for f in files if f.suffix.lower() == ".ltproj"]
    files = [f for f in files if f not in projects]
    if files:
        window.add_paths(files, allow_any=True)
    if "--editor" in argv:
        projects.append(Path(argv[argv.index("--editor") + 1]))
    for proj in projects:        # double-clicked project file, or --editor <file>
        QTimer.singleShot(200, lambda p=proj: window._launch_editor(p))
    if "--hidden" in argv:      # automated tests: render normally but never appear on the desktop
        window.setAttribute(Qt.WA_DontShowOnScreen, True)
    window.show()
    if not (shot or "--hidden" in argv or "--autostart" in argv):   # not during automated tests
        window.start_update_check()
    if "--autostart" in argv:
        def finished(done: int, failed: int) -> None:
            def wrap_up() -> None:
                if shot:
                    window.grab().save(shot)
                window.close()
                app.exit(0 if failed == 0 and done > 0 else 1)
            QTimer.singleShot(1500, wrap_up)

        window.on_batch_finished = finished
        QTimer.singleShot(300, window.start)
    elif shot:
        def snap() -> None:
            window.grab().save(shot)
            window.close()
            app.exit(0)
        QTimer.singleShot(2500, snap)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
