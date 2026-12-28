@echo off
rem Troubleshooting launcher: same app, but keeps a console open so error messages stay visible.
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" -m app %*
echo.
echo Local Transcriber has closed. Press any key to close this window.
pause >nul
