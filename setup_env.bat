@echo off
echo ==========================================
echo Setting up Supervised Learning Environment
echo ==========================================

:: check if python exists
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: Python is not installed or not in PATH.
    pause
    exit /b
)

echo Creating virtual environment (.venv)...
python -m venv .venv

echo Activating virtual environment...
call .venv\Scripts\activate

echo Upgrading pip...
python -m pip install --upgrade pip

echo.
echo ==========================================
echo Installing PyTorch (Nightly with CUDA 13.0)
echo ==========================================
:: Specific command for CUDA 13 support as requested in project
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu130

echo.
echo ==========================================
echo Installing project dependencies
echo ==========================================
pip install -r requirements.txt

echo.
echo ==========================================
echo Setup Complete!
echo.
echo To activate the environment manually, run:
echo    .venv\Scripts\activate
echo.
echo To run the project:
echo    jupyter notebook
echo ==========================================
pause
