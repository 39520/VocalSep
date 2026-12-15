@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo.
    echo   Setup not finished. Run this once in this folder:
    echo.
    echo       powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1
    echo.
    echo   Then double-click this file again to open the app.
    echo.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" app.py
