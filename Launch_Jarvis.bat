@echo off
set "PROJECT_DIR=%~dp0"
set "PYTHONW=%PROJECT_DIR%.venv\Scripts\pythonw.exe"

if not exist "%PYTHONW%" set "PYTHONW=%PROJECT_DIR%venv\Scripts\pythonw.exe"
if not exist "%PYTHONW%" set "PYTHONW=%PROJECT_DIR%voice-env\Scripts\pythonw.exe"

if not exist "%PYTHONW%" (
    echo No project virtual environment found. Follow the setup steps in README.md.
    pause
    exit /b 1
)

cd /d "%PROJECT_DIR%"
start "" "%PYTHONW%" "%PROJECT_DIR%assistant.py"