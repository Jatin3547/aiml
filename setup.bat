@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>&1 || (echo Python 3.11 is required.& exit /b 1)
where uv >nul 2>&1 || (echo uv is required. Install it from https://docs.astral.sh/uv/.& exit /b 1)
if not exist .venv uv venv --python 3.11
if errorlevel 1 (echo Could not create the Python environment.& exit /b 1)
uv sync
if errorlevel 1 (echo Dependency setup failed. Check the messages above.& exit /b 1)
echo ParkSight environment is ready.
