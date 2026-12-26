@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" liquidity_engine.py
if errorlevel 1 (
    echo.
    echo UPDATE FAILED. Do not trade from the old page.
    echo Read the error above, then try again. Press any key to close...
    pause >nul
    exit /b 1
)
start "" "docs\index.html"
