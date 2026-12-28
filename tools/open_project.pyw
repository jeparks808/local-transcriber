"""Opens a .ltproj file (double-clicked in Explorer) in Local Transcriber's editor."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from app.gui import main  # noqa: E402

raise SystemExit(main(sys.argv[1:]))
