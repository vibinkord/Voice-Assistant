@echo off
set "PROJECT_DIR=%~dp0"
set "PYTHON=%PROJECT_DIR%venv\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo No project virtual environment found. Follow the setup steps in README.md.
    pause
    exit /b 1
)

cd /d "%PROJECT_DIR%"
start "" "%PYTHON%" -m jarvis.main