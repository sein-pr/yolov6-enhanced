# ========================================
# YOLOv6 Enhanced Environment Setup (pip-based)
# ========================================

Write-Host ""
Write-Host "========================================"
Write-Host "YOLOv6 Enhanced Environment Setup (pip)"
Write-Host "========================================"
Write-Host ""

# Check if conda is available
if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
    Write-Host "ERROR: Conda not found!" -ForegroundColor Red
    Write-Host "Please install Anaconda or Miniconda first."
    Write-Host "Download from: https://www.anaconda.com/products/distribution"
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host "[1/6] Creating conda environment 'yolov6_enhanced' with Python 3.8..." -ForegroundColor Green
conda create -n yolov6_enhanced python=3.8 -y

if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Failed to create conda environment" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host ""
Write-Host "[2/6] Activating environment..." -ForegroundColor Green
# Note: In PowerShell, we need to initialize conda first
conda init powershell
# Refresh the current session
. $PROFILE
conda activate yolov6_enhanced

Write-Host ""
Write-Host "[3/6] Upgrading pip..." -ForegroundColor Green
python -m pip install --upgrade pip

Write-Host ""
Write-Host "[4/6] Installing PyTorch with CUDA 11.8 support (via pip)..." -ForegroundColor Green
Write-Host "This may take 5-10 minutes..."

# Try CUDA version first
$cudaSuccess = $false
try {
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    if ($LASTEXITCODE -eq 0) {
        $cudaSuccess = $true
    }
} catch {
    Write-Host "Failed to install CUDA version" -ForegroundColor Yellow
}

if (-not $cudaSuccess) {
    Write-Host "WARNING: Installing CPU-only version of PyTorch..." -ForegroundColor Yellow
    pip install torch torchvision torchaudio
}

Write-Host ""
Write-Host "[5/6] Installing YOLOv6 dependencies..." -ForegroundColor Green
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

# pycocotools - use Windows-compatible version
Write-Host "Installing pycocotools..."
try {
    pip install pycocotools-windows
} catch {
    Write-Host "Trying alternative pycocotools installation..." -ForegroundColor Yellow
    pip install pycocotools
}

if ($LASTEXITCODE -ne 0) {
    Write-Host "WARNING: Some packages may have failed to install" -ForegroundColor Yellow
    Write-Host "You can try installing them manually later" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "[6/6] Verifying installation..." -ForegroundColor Green
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"

# Test other key packages
Write-Host ""
Write-Host "Testing installed packages..." -ForegroundColor Green
python -c "import numpy; print(f'✓ numpy: {numpy.__version__}')"
python -c "import cv2; print(f'✓ opencv: {cv2.__version__}')"
python -c "import yaml; print('✓ PyYAML: OK')"
python -c "import tensorboard; print('✓ tensorboard: OK')"
python -c "try:`n    import pycocotools`n    print('✓ pycocotools: OK')`nexcept:`n    print('⚠ pycocotools: FAILED (optional)')"

Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "Setup Complete!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host ""
Write-Host "To activate this environment, run:"
Write-Host "  conda activate yolov6_enhanced" -ForegroundColor Cyan
Write-Host ""
Write-Host "To test the enhanced model, run:"
Write-Host "  python test_enhanced_model.py" -ForegroundColor Cyan
Write-Host ""
Write-Host "To start training, run:"
Write-Host "  python tools/train.py --batch 32 --conf configs/yolov6s_disease_detection_finetune.py --data dataset/data.yaml --epochs 200 --device 0" -ForegroundColor Cyan
Write-Host ""
Read-Host "Press Enter to exit"


