@echo off
rem Starts Local Transcriber without leaving a console window open.
rem Files dragged onto this launcher (or onto the desktop shortcut) are added to the queue.
cd /d "%~dp0"
start "" "%~dp0.venv\Scripts\pythonw.exe" -m app %*
