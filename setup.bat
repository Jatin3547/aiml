@echo off
setlocal
cd /d "%~dp0"

where python >nul 2>&1 || (echo Python 3.11+ is required.& exit /b 1)
where uv >nul 2>&1 || (echo uv is required. Install it from https://docs.astral.sh/uv/.& exit /b 1)

if not defined UV_PROJECT_ENVIRONMENT (
  set "UV_PROJECT_ENVIRONMENT=%LOCALAPPDATA%\ParkSight\venv"
)

if not exist "%UV_PROJECT_ENVIRONMENT%\Scripts\python.exe" (
  uv venv "%UV_PROJECT_ENVIRONMENT%" --python 3.11
  if errorlevel 1 (echo Failed to create the Python environment at "%UV_PROJECT_ENVIRONMENT%".& exit /b 1)
)

uv sync --locked
if errorlevel 1 (echo Dependency installation failed. Check the error above.& exit /b 1)

"%UV_PROJECT_ENVIRONMENT%\Scripts\python.exe" -m ipykernel install --user --name parksight --display-name "Python (ParkSight)"
if errorlevel 1 (echo Jupyter kernel installation failed. Check the error above.& exit /b 1)

if not exist "models\custom_cnn_colab_v3.keras" echo Warning: Custom CNN weights ^(models\custom_cnn_colab_v3.keras^) are missing.
if not exist "models\custom_cnn_colab_v3.metadata.json" echo Warning: Custom CNN metadata ^(models\custom_cnn_colab_v3.metadata.json^) is missing.

echo ParkSight environment is ready at "%UV_PROJECT_ENVIRONMENT%".
echo Run start_parksight.bat to launch the application.
endlocal
