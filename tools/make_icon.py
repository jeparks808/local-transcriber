"""Draws the application icon (app/assets/icon.ico). Run once; safe to re-run."""
import sys
from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter

ROOT = Path(__file__).resolve().parent.parent
target = ROOT / "app" / "assets" / "icon.ico"
target.parent.mkdir(parents=True, exist_ok=True)

app = QGuiApplication(sys.argv[:1])
size = 256
img = QImage(size, size, QImage.Format_ARGB32)
img.fill(Qt.transparent)
p = QPainter(img)
p.setRenderHint(QPainter.Antialiasing)
p.setPen(Qt.NoPen)
p.setBrush(QColor("#2f6fed"))
p.drawRoundedRect(QRectF(8, 8, size - 16, size - 16), 52, 52)
p.setBrush(QColor("#ffffff"))
heights = [56, 104, 160, 88, 132, 64]            # a simple waveform
bar_w, gap = 22, 12
x = (size - (len(heights) * bar_w + (len(heights) - 1) * gap)) / 2
for h in heights:
    p.drawRoundedRect(QRectF(x, (size - h) / 2, bar_w, h), 11, 11)
    x += bar_w + gap
p.end()
ok = img.save(str(target), "ICO")
img.save(str(target.with_suffix(".png")), "PNG")
print("icon written:" if ok else "FAILED to write:", target)
sys.exit(0 if ok else 1)
