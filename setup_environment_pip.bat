@echo off
REM ========================================
REM YOLOv6 Enhanced Environment Setup (pip-based)
REM ========================================

echo.
echo ========================================
echo YOLOv6 Enhanced Environment Setup (pip)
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

echo [1/6] Creating conda environment 'yolov6_enhanced' with Python 3.8...
call conda create -n yolov6_enhanced python=3.8 -y

if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Failed to create conda environment
    pause
    exit /b 1
)

echo.
echo [2/6] Activating environment...
call conda activate yolov6_enhanced

echo.
echo [3/6] Upgrading pip...
python -m pip install --upgrade pip

echo.
echo [4/6] Installing PyTorch with CUDA 11.8 support (via pip)...
echo This may take 5-10 minutes...

REM Try CUDA version first
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

if %ERRORLEVEL% NEQ 0 (
    echo WARNING: Failed to install PyTorch with CUDA. Installing CPU version...
    pip install torch torchvision torchaudio
)

echo.
echo [5/6] Installing YOLOv6 dependencies...
pip install numpy>=1.24.0
pip install opencv-python>=4.1.2
pip install PyYAML>=5.3.1
pip install scipy>=1.4.1
pip install tqdm>=4.41.0
pip install addict>=2.4.0
pip install tensorboard>=2.7.0
pip install onnx>=1.10.0
pip install onnx-simplifier>=0.3.6
pip install thop

REM pycocotools - use Windows-compatible version
echo Installing pycocotools...
pip install pycocotools-windows
if %ERRORLEVEL% NEQ 0 (
    echo Trying alternative pycocotools installation...
    pip install pycocotools
)

echo.
echo [6/6] Verifying installation...
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"

echo.
echo Testing installed packages...
python -c "import numpy; print(f'numpy: {numpy.__version__}')"
python -c "import cv2; print(f'opencv: {cv2.__version__}')"
python -c "import yaml; print('PyYAML: OK')"
python -c "import tensorboard; print('tensorboard: OK')"

echo.
echo ========================================
echo Setup Complete!
echo ========================================
echo.
echo To activate this environment, run:
echo   conda activate yolov6_enhanced
echo.
echo To test the enhanced model, run:
echo   python test_enhanced_model.py
echo.
echo To start training, run:
echo   python tools/train.py --batch 32 --conf configs/yolov6s_disease_detection_finetune.py --data dataset/data.yaml --epochs 200 --device 0
echo.
pause


