@echo off
REM ========================================
REM YOLOv6 Enhanced - Simple Setup
REM ========================================

echo.
echo ========================================
echo YOLOv6 Enhanced - Simple Setup
echo ========================================
echo.

REM Check if conda is available
where conda >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Conda not found!
    echo Please install Anaconda or Miniconda first.
    pause
    exit /b 1
)

echo [1/5] Removing old environment if exists...
call conda env remove -n yolov6_enhanced -y 2>nul

echo.
echo [2/5] Creating conda environment with Python 3.8...
echo This may take 2-3 minutes...
call conda create -n yolov6_enhanced python=3.8 -y

if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Failed to create conda environment
    pause
    exit /b 1
)

echo.
echo [3/5] Installing PyTorch via pip...
echo This may take 5-10 minutes...

call conda run -n yolov6_enhanced python -m pip install --upgrade pip
call conda run -n yolov6_enhanced pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

if %ERRORLEVEL% NEQ 0 (
    echo WARNING: CUDA version failed, trying CPU version...
    call conda run -n yolov6_enhanced pip install torch torchvision torchaudio
)

echo.
echo [4/5] Installing YOLOv6 dependencies...
call conda run -n yolov6_enhanced pip install numpy>=1.24.0
call conda run -n yolov6_enhanced pip install opencv-python>=4.1.2
call conda run -n yolov6_enhanced pip install PyYAML>=5.3.1
call conda run -n yolov6_enhanced pip install scipy>=1.4.1
call conda run -n yolov6_enhanced pip install tqdm>=4.41.0
call conda run -n yolov6_enhanced pip install addict>=2.4.0
call conda run -n yolov6_enhanced pip install tensorboard>=2.7.0
call conda run -n yolov6_enhanced pip install onnx>=1.10.0
call conda run -n yolov6_enhanced pip install thop

echo Installing pycocotools...
call conda run -n yolov6_enhanced pip install pycocotools-windows 2>nul
if %ERRORLEVEL% NEQ 0 (
    call conda run -n yolov6_enhanced pip install pycocotools
)

echo Skipping onnx-simplifier (optional)...

echo.
echo [5/5] Verifying installation...
call conda run -n yolov6_enhanced python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"

echo.
echo Testing packages...
call conda run -n yolov6_enhanced python -c "import numpy; print('numpy OK')"
call conda run -n yolov6_enhanced python -c "import cv2; print('opencv OK')"
call conda run -n yolov6_enhanced python -c "import yaml; print('PyYAML OK')"

echo.
echo ========================================
echo Setup Complete!
echo ========================================
echo.
echo To use YOLOv6, activate the environment:
echo   conda activate yolov6_enhanced
echo.
echo Then test the enhanced model:
echo   python test_enhanced_model.py
echo.
pause

