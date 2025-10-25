# ========================================
# YOLOv6 Enhanced Environment Setup (PowerShell)
# ========================================

Write-Host ""
Write-Host "========================================"
Write-Host "YOLOv6 Enhanced Environment Setup"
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

Write-Host "[1/5] Creating conda environment 'yolov6_enhanced'..." -ForegroundColor Green
conda create -n yolov6_enhanced python=3.8 -y

if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Failed to create conda environment" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host ""
Write-Host "[2/5] Activating environment..." -ForegroundColor Green
conda activate yolov6_enhanced

Write-Host ""
Write-Host "[3/5] Installing PyTorch with CUDA support..." -ForegroundColor Green
Write-Host "This may take a few minutes..."
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

if ($LASTEXITCODE -ne 0) {
    Write-Host "WARNING: Failed to install PyTorch with CUDA. Trying CPU version..." -ForegroundColor Yellow
    conda install pytorch torchvision torchaudio cpuonly -c pytorch -y
}

Write-Host ""
Write-Host "[4/5] Installing YOLOv6 dependencies..." -ForegroundColor Green
pip install -r requirements.txt

if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Failed to install requirements" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host ""
Write-Host "[5/5] Verifying installation..." -ForegroundColor Green
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"

Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "Setup Complete!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host ""
Write-Host "To activate this environment, run:"
Write-Host "  conda activate yolov6_enhanced" -ForegroundColor Cyan
Write-Host ""
Write-Host "To test the installation, run:"
Write-Host "  python test_enhanced_model.py" -ForegroundColor Cyan
Write-Host ""
Read-Host "Press Enter to exit"


