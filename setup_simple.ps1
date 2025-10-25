# ========================================
# YOLOv6 Enhanced - Simple Setup (Fixed)
# ========================================

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "YOLOv6 Enhanced - Simple Setup" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check if conda is available
if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
    Write-Host "ERROR: Conda not found!" -ForegroundColor Red
    Write-Host "Please install Anaconda or Miniconda first."
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host "[1/5] Removing old environment if exists..." -ForegroundColor Green
conda env remove -n yolov6_enhanced -y 2>$null

Write-Host ""
Write-Host "[2/5] Creating conda environment with Python 3.8..." -ForegroundColor Green
Write-Host "This may take 2-3 minutes..." -ForegroundColor Yellow
conda create -n yolov6_enhanced python=3.8 -y

if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Failed to create conda environment" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host ""
Write-Host "[3/5] Installing PyTorch and dependencies via pip..." -ForegroundColor Green
Write-Host "This may take 5-10 minutes..." -ForegroundColor Yellow

# Activate and install in one go
conda run -n yolov6_enhanced python -m pip install --upgrade pip
conda run -n yolov6_enhanced pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

if ($LASTEXITCODE -ne 0) {
    Write-Host "WARNING: CUDA version failed, trying CPU version..." -ForegroundColor Yellow
    conda run -n yolov6_enhanced pip install torch torchvision torchaudio
}

Write-Host ""
Write-Host "[4/5] Installing YOLOv6 dependencies..." -ForegroundColor Green
conda run -n yolov6_enhanced pip install numpy>=1.24.0
conda run -n yolov6_enhanced pip install opencv-python>=4.1.2
conda run -n yolov6_enhanced pip install PyYAML>=5.3.1
conda run -n yolov6_enhanced pip install scipy>=1.4.1
conda run -n yolov6_enhanced pip install tqdm>=4.41.0
conda run -n yolov6_enhanced pip install addict>=2.4.0
conda run -n yolov6_enhanced pip install tensorboard>=2.7.0
conda run -n yolov6_enhanced pip install onnx>=1.10.0
conda run -n yolov6_enhanced pip install thop

# Try pycocotools
Write-Host "Installing pycocotools..." -ForegroundColor Green
conda run -n yolov6_enhanced pip install pycocotools-windows 2>$null
if ($LASTEXITCODE -ne 0) {
    conda run -n yolov6_enhanced pip install pycocotools
}

# Skip onnx-simplifier (optional, requires cmake)
Write-Host "Skipping onnx-simplifier (optional, requires cmake)..." -ForegroundColor Yellow

Write-Host ""
Write-Host "[5/5] Verifying installation..." -ForegroundColor Green
conda run -n yolov6_enhanced python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"

Write-Host ""
Write-Host "Testing key packages..." -ForegroundColor Green
conda run -n yolov6_enhanced python -c "import numpy; print(f'✓ numpy: {numpy.__version__}')"
conda run -n yolov6_enhanced python -c "import cv2; print(f'✓ opencv: {cv2.__version__}')"
conda run -n yolov6_enhanced python -c "import yaml; print('✓ PyYAML: OK')"
conda run -n yolov6_enhanced python -c "import tensorboard; print('✓ tensorboard: OK')"

Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "✓ Setup Complete!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host ""
Write-Host "To use YOLOv6, you must activate the environment:" -ForegroundColor Yellow
Write-Host "  conda activate yolov6_enhanced" -ForegroundColor Cyan
Write-Host ""
Write-Host "Then test the enhanced model:" -ForegroundColor Yellow
Write-Host "  python test_enhanced_model.py" -ForegroundColor Cyan
Write-Host ""
Write-Host "To start training:" -ForegroundColor Yellow
Write-Host "  python tools/train.py --batch 32 --conf configs/yolov6s_disease_detection_finetune.py --data dataset/data.yaml --epochs 200 --device 0" -ForegroundColor Cyan
Write-Host ""
Read-Host "Press Enter to exit"
