# 🔧 YOLOv6 Enhanced - Environment Setup Guide

This guide will help you set up a Python environment with all required packages for training your enhanced YOLOv6 disease detection model.

---

## 🚀 Quick Setup (Automated)

### **Option A: PowerShell Script (Recommended for Windows)**

```powershell
# Run the automated setup script
.\setup_environment.ps1
```

### **Option B: Batch File**

```cmd
# Run the automated setup script
setup_environment.bat
```

**The script will:**
1. ✅ Create a new conda environment named `yolov6_enhanced`
2. ✅ Install Python 3.8
3. ✅ Install PyTorch with CUDA support (or CPU if CUDA unavailable)
4. ✅ Install all YOLOv6 dependencies
5. ✅ Verify the installation

---

## 📋 Manual Setup (Step-by-Step)

If you prefer manual installation or the automated script doesn't work:

### **Step 1: Create Conda Environment**

```powershell
# Create new environment with Python 3.8
conda create -n yolov6_enhanced python=3.8 -y

# Activate the environment
conda activate yolov6_enhanced
```

### **Step 2: Install PyTorch**

Choose based on your GPU:

#### **For NVIDIA GPU (CUDA 11.8):**
```powershell
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y
```

#### **For NVIDIA GPU (CUDA 12.1):**
```powershell
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y
```

#### **For CPU Only (No GPU):**
```powershell
conda install pytorch torchvision torchaudio cpuonly -c pytorch -y
```

### **Step 3: Install YOLOv6 Dependencies**

```powershell
pip install -r requirements.txt
```

### **Step 4: Verify Installation**

```powershell
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
```

**Expected Output:**
```
PyTorch: 2.1.0+cu118
CUDA: True
```

---

## 📦 Required Packages

The following packages will be installed:

| Package | Version | Purpose |
|---------|---------|---------|
| **torch** | ≥1.8.0 | Deep learning framework |
| **torchvision** | ≥0.9.0 | Computer vision utilities |
| **numpy** | ≥1.24.0 | Numerical computing |
| **opencv-python** | ≥4.1.2 | Image processing |
| **PyYAML** | ≥5.3.1 | Configuration files |
| **scipy** | ≥1.4.1 | Scientific computing |
| **tqdm** | ≥4.41.0 | Progress bars |
| **addict** | ≥2.4.0 | Dictionary utilities |
| **tensorboard** | ≥2.7.0 | Training visualization |
| **pycocotools** | ≥2.0 | COCO evaluation |
| **onnx** | ≥1.10.0 | Model export |
| **onnx-simplifier** | ≥0.3.6 | ONNX optimization |
| **thop** | latest | FLOPs computation |

---

## ✅ Verify Installation

### **Test 1: Import PyTorch**
```powershell
python -c "import torch; print('PyTorch OK')"
```

### **Test 2: Check CUDA**
```powershell
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'CUDA Version: {torch.version.cuda}')"
```

### **Test 3: Check GPU**
```powershell
python -c "import torch; print(f'GPU Count: {torch.cuda.device_count()}'); print(f'GPU Name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
```

### **Test 4: Validate Enhanced Model**
```powershell
python test_enhanced_model.py
```

**Expected Output:**
```
✓ Configuration loaded successfully
✓ Model built successfully
✓ Forward pass successful
✓ Found 42 CBAM modules
✓ All tests passed successfully!
```

---

## 🔍 Troubleshooting

### **Issue: "conda: command not found"**

**Solution:** Add Anaconda to your PATH or use Anaconda Prompt

```powershell
# Find your Anaconda installation path
# Usually: C:\Users\<username>\anaconda3\Scripts\

# Add to PATH temporarily (in PowerShell)
$env:Path += ";C:\Users\$env:USERNAME\anaconda3\Scripts"
```

### **Issue: PyTorch CUDA not available**

**Check CUDA version:**
```powershell
nvidia-smi
```

**Reinstall PyTorch with correct CUDA version:**
```powershell
# For CUDA 11.8
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

# For CUDA 12.1
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y
```

### **Issue: "No module named 'pycocotools'"**

**Windows fix:**
```powershell
pip install pycocotools-windows
```

**Or:**
```powershell
pip install "git+https://github.com/philferriere/cocoapi.git#subdirectory=PythonAPI"
```

### **Issue: Out of disk space**

**Check disk space:**
```powershell
Get-PSDrive C
```

Conda packages can be large (5-10 GB). Ensure you have at least 20 GB free.

### **Issue: Permission denied**

**Run PowerShell as Administrator:**
1. Right-click on PowerShell
2. Select "Run as Administrator"
3. Navigate to YOLOv6 directory
4. Run setup script again

---

## 🎯 GPU Requirements

### **Minimum:**
- **NVIDIA GPU:** GTX 1060 (6GB VRAM)
- **CUDA:** 11.0 or higher
- **Driver:** 450.x or higher

### **Recommended:**
- **NVIDIA GPU:** RTX 3060 or better (12GB+ VRAM)
- **CUDA:** 11.8 or 12.1
- **Driver:** Latest version

### **Check Your GPU:**
```powershell
# Check GPU info
nvidia-smi

# Check CUDA version
nvcc --version
```

---

## 📊 Environment Information

After setup, you can check your environment:

```powershell
# Activate environment
conda activate yolov6_enhanced

# List installed packages
conda list

# Check Python version
python --version

# Check PyTorch version
python -c "import torch; print(torch.__version__)"

# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Check GPU name
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

---

## 🔄 Managing the Environment

### **Activate Environment:**
```powershell
conda activate yolov6_enhanced
```

### **Deactivate Environment:**
```powershell
conda deactivate
```

### **Remove Environment (if needed):**
```powershell
conda deactivate
conda remove -n yolov6_enhanced --all -y
```

### **Update Packages:**
```powershell
conda activate yolov6_enhanced
pip install --upgrade -r requirements.txt
```

### **Export Environment (for sharing):**
```powershell
conda activate yolov6_enhanced
conda env export > environment.yml
```

### **Create from exported environment:**
```powershell
conda env create -f environment.yml
```

---

## 🚀 After Installation

Once your environment is set up:

1. **Activate the environment:**
   ```powershell
   conda activate yolov6_enhanced
   ```

2. **Verify the enhanced model:**
   ```powershell
   python test_enhanced_model.py
   ```

3. **Download pretrained weights (optional):**
   ```powershell
   mkdir weights
   Invoke-WebRequest -Uri "https://github.com/meituan/YOLOv6/releases/download/0.4.0/yolov6s.pt" -OutFile "weights/yolov6s.pt"
   ```

4. **Start training:**
   ```powershell
   python tools/train.py --batch 32 --conf configs/yolov6s_disease_detection_finetune.py --data dataset/data.yaml --epochs 200 --device 0 --name tomato_disease_enhanced
   ```

---

## 📝 Quick Reference

### **Common Commands:**

```powershell
# Activate environment
conda activate yolov6_enhanced

# Test installation
python test_enhanced_model.py

# Train model
python tools/train.py --batch 32 --conf configs/yolov6s_disease_detection_finetune.py --data dataset/data.yaml --epochs 200 --device 0

# Evaluate model
python tools/eval.py --data dataset/data.yaml --weights runs/train/*/weights/best_ckpt.pt --device 0

# Run inference
python tools/infer.py --weights runs/train/*/weights/best_ckpt.pt --source dataset/images/test/ --device 0

# Monitor with TensorBoard
tensorboard --logdir runs/train
```

---

## 💡 Tips

1. **Always activate the environment** before running any YOLOv6 commands
2. **Keep your GPU drivers updated** for best performance
3. **Monitor GPU memory** with `nvidia-smi` during training
4. **Use TensorBoard** to visualize training progress
5. **Save your environment** with `conda env export` for reproducibility

---

## 📞 Support

If you encounter issues:

1. Check this troubleshooting section
2. Verify all packages are installed: `conda list`
3. Test PyTorch CUDA: `python -c "import torch; print(torch.cuda.is_available())"`
4. Run validation: `python test_enhanced_model.py`

---

**Environment setup complete! You're ready to train your disease detection model!** 🎉


