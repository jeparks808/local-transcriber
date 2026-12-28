"""Light and dark themes shared by the dashboard and the editor."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette

# Speaker colours readable on both backgrounds (light variant, dark variant).
SPEAKER_COLOURS = [("#2f6fed", "#7aa7ff"), ("#c2410c", "#ff9a62"), ("#1d9a6c", "#4fd6a2"), ("#9333ea", "#c58bff"),
                   ("#b45309", "#f0b35a"), ("#0e7490", "#5ecbe6"), ("#be185d", "#ff7fb4"), ("#4d7c0f", "#a6d95a")]

# Every colour used by the light stylesheet, and what it becomes in the dark one.
_DARK = {
    "#f4f5f7": "#16181d", "#ffffff": "#1f2229", "#d9dce3": "#343843", "#30343c": "#e3e6ec", "#c3c8d2": "#444a57",
    "#eef2fb": "#2a3040", "#9aa0ab": "#6c7280", "#f0f1f4": "#23262d", "#2f6fed": "#3d7bf2", "#2459c4": "#5a90f5",
    "#a9c0f3": "#2b3a5c", "#f4f6fb": "#8d95a5", "#a8b0c0": "#4a5160", "#fbfcfe": "#1b1e24", "#4a5160": "#b3b9c5",
    "#eaf1ff": "#22304f", "#fff4d6": "#3a3113", "#e8c770": "#6e5a1c", "#5c4400": "#f1dc9a", "#666c78": "#9299a6",
    "#6b7280": "#8d95a5", "#c9cdd6": "#3c414d", "#1d9a6c": "#27b382", "#eceef2": "#2a2e37", "#f0f2f6": "#262a32",
}

EXTRA_QSS = """
QToolBar { background: #ffffff; border: none; border-bottom: 1px solid #d9dce3; spacing: 4px; padding: 4px; }
QToolButton { padding: 5px 9px; border: 1px solid transparent; border-radius: 6px; }
QToolButton:hover { background: #eef2fb; border-color: #c3c8d2; }
QToolButton:checked { background: #eaf1ff; border-color: #2f6fed; }
QTextEdit#transcript { background: #ffffff; border: 1px solid #d9dce3; border-radius: 6px; padding: 6px; }
QLineEdit, QComboBox, QSpinBox { background: #ffffff; border: 1px solid #c3c8d2; border-radius: 5px; padding: 3px 6px; }
/* Once a box has a border here, Qt leaves its arrows and check marks to the style sheet as well. */
QComboBox::drop-down { subcontrol-origin: border; subcontrol-position: center right; width: 22px; border: none; }
QComboBox::down-arrow { image: url("@assets/arrow-down.svg"); width: 11px; height: 11px; }
QSpinBox { padding-right: 24px; }
QSpinBox::up-button, QSpinBox::down-button { subcontrol-origin: border; width: 22px; border: none;
    border-left: 1px solid #d9dce3; background: transparent; }
QSpinBox::up-button { subcontrol-position: top right; border-top-right-radius: 5px; }
QSpinBox::down-button { subcontrol-position: bottom right; border-bottom-right-radius: 5px; }
QSpinBox::up-button:hover, QSpinBox::down-button:hover { background: #eef2fb; }
QSpinBox::up-arrow { image: url("@assets/arrow-up.svg"); width: 9px; height: 9px; }
QSpinBox::down-arrow { image: url("@assets/arrow-down.svg"); width: 9px; height: 9px; }
QCheckBox::indicator { width: 14px; height: 14px; border: 1px solid #6b7280; border-radius: 3px; background: #ffffff; }
QCheckBox::indicator:checked { background: #2f6fed; border-color: #2f6fed; image: url("@assets/check.svg"); }
QStatusBar { background: #f0f2f6; }
QWidget#findbar { background: #f0f2f6; border: 1px solid #d9dce3; border-radius: 6px; }
"""


def is_dark(name: str) -> bool:
    return name == "dark"


def stylesheet(base_qss: str, name: str) -> str:
    qss = (base_qss + EXTRA_QSS).replace("@assets", (Path(__file__).resolve().parent / "assets").as_posix())
    if is_dark(name):
        for light, dark in _DARK.items():
            qss = qss.replace(light, "\0" + dark[1:])      # two-step so replacements never chain
        qss = qss.replace("\0", "#").replace("color: white", "color: #ffffff")
    return qss


def palette(name: str) -> QPalette:
    dark = is_dark(name)
    p = QPalette()
    ink, soft = QColor("#e6e8ee" if dark else "#1f232b"), QColor("#6c7280" if dark else "#9aa0ab")
    roles = {
        QPalette.Window: ("#f4f5f7", "#16181d"), QPalette.Base: ("#ffffff", "#1f2229"),
        QPalette.AlternateBase: ("#f6f7f9", "#23262d"), QPalette.Button: ("#ffffff", "#262a32"),
        QPalette.ToolTipBase: ("#ffffff", "#2a2e37"), QPalette.Highlight: ("#2f6fed", "#3d7bf2"),
        QPalette.HighlightedText: ("#ffffff", "#ffffff"), QPalette.Light: ("#ffffff", "#343843"),
        QPalette.Midlight: ("#e9ebf0", "#2a2e37"), QPalette.Mid: ("#c3c8d2", "#444a57"),
        QPalette.Dark: ("#9aa0ab", "#6c7280"), QPalette.Shadow: ("#6b7080", "#000000"),
        QPalette.Link: ("#2459c4", "#7aa7ff"),
    }
    for role, (light_c, dark_c) in roles.items():
        p.setColor(role, QColor(dark_c if dark else light_c))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText, QPalette.ToolTipText):
        p.setColor(role, ink)
        p.setColor(QPalette.Disabled, role, soft)
    p.setColor(QPalette.PlaceholderText, QColor("#7b8290" if dark else "#8a909c"))
    return p


def apply(app, base_qss: str, name: str) -> None:
    try:
        app.styleHints().setColorScheme(Qt.ColorScheme.Dark if is_dark(name) else Qt.ColorScheme.Light)
    except Exception:
        pass
    app.setPalette(palette(name))
    app.setStyleSheet(stylesheet(base_qss, name))


def speaker_colour(index: int, name: str) -> QColor:
    light, dark = SPEAKER_COLOURS[index % len(SPEAKER_COLOURS)]
    return QColor(dark if is_dark(name) else light)
