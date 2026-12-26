@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" liquidity_engine.py
if errorlevel 1 (
    echo.
    echo Monitor failed. Press any key to close...
    pause >nul
    exit /b 1
)
start "" "docs\index.html"
