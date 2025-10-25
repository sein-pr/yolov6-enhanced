@echo off
REM ========================================
REM YOLOv6 Enhanced Environment Setup
REM ========================================

echo.
echo ========================================
echo YOLOv6 Enhanced Environment Setup
echo ========================================
echo.

REM Check if conda is available
where conda >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Conda not found! Please install Anaconda or Miniconda first.
    echo Download from: https://www.anaconda.com/products/distribution
    pause
    exit /b 1
)

echo [1/5] Creating conda environment 'yolov6_enhanced'...
call conda create -n yolov6_enhanced python=3.8 -y

if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Failed to create conda environment
    pause
    exit /b 1
)

echo.
echo [2/5] Activating environment...
call conda activate yolov6_enhanced

echo.
echo [3/5] Installing PyTorch with CUDA support...
echo This may take a few minutes...
call conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

if %ERRORLEVEL% NEQ 0 (
    echo WARNING: Failed to install PyTorch with CUDA. Trying CPU version...
    call conda install pytorch torchvision torchaudio cpuonly -c pytorch -y
)

echo.
echo [4/5] Installing YOLOv6 dependencies...
call pip install -r requirements.txt

if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Failed to install requirements
    pause
    exit /b 1
)

echo.
echo [5/5] Verifying installation...
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"

echo.
echo ========================================
echo Setup Complete!
echo ========================================
echo.
echo To activate this environment, run:
echo   conda activate yolov6_enhanced
echo.
echo To test the installation, run:
echo   python test_enhanced_model.py
echo.
pause


