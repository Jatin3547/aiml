@echo off
setlocal
cd /d "%~dp0"

if not defined UV_PROJECT_ENVIRONMENT (
    set "UV_PROJECT_ENVIRONMENT=%LOCALAPPDATA%\ParkSight\venv"
)
set "PYTHON_EXE=%UV_PROJECT_ENVIRONMENT%\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
    if exist ".venv\Scripts\python.exe" (
        set "PYTHON_EXE=.venv\Scripts\python.exe"
    ) else (
        echo ParkSight virtual environment not found at "%UV_PROJECT_ENVIRONMENT%".
        echo Run setup.bat first to install Python dependencies from uv.lock.
        pause
        exit /b 1
    )
)

echo Starting ParkSight...
echo Using Python: %PYTHON_EXE%

"%PYTHON_EXE%" -m parksight.startup

endlocal
