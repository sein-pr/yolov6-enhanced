# Simple Kaggle Notebook Template
## Copy each section into separate cells in Kaggle

---

## Cell 1: Setup (Type: Code)

```python
# Clone and setup YOLOv6
!git clone https://github.com/meituan/YOLOv6.git
%cd YOLOv6
!pip install -q -r requirements.txt

# Check GPU
import torch
print(f"✅ GPU: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"   Device: {torch.cuda.get_device_name(0)}")
```

---

## Cell 2: Link Dataset (Type: Code)

```python
# Link your uploaded dataset
import os

# CHANGE THIS to your dataset name!
dataset_name = "your-dataset-name"  # UPDATE THIS!

# Create symlink
if not os.path.exists('/kaggle/working/dataset'):
    os.symlink(f'/kaggle/input/{dataset_name}', '/kaggle/working/dataset')

# Verify
!ls /kaggle/working/dataset/images/
```

---

## Cell 3: Download Weights (Type: Code)

```python
# Download pretrained weights
!mkdir -p weights
!wget -q -O weights/yolov6s.pt https://github.com/meituan/YOLOv6/releases/download/0.4.0/yolov6s.pt
print("✅ Weights downloaded")
```

---

## Cell 4: Create Config Files (Type: Code)

```python
# Create data.yaml
data_yaml = '''train: /kaggle/working/dataset/images/train
val: /kaggle/working/dataset/images/valid
test: /kaggle/working/dataset/images/test

is_coco: False
nc: 9

names: ['Early Blight', 'Healthy', 'Late Blight', 'Leaf Miner', 
        'Leaf Mold', 'Mosaic Virus', 'Septoria', 'Spider Mites', 
        'Yellow Leaf Curl Virus']
'''

os.makedirs('data', exist_ok=True)
with open('data/disease.yaml', 'w') as f:
    f.write(data_yaml)

print("✅ Config created")
```

---

## Cell 5: OPTION - Use Standard YOLOv6 (Type: Code)

**If you want to use STANDARD YOLOv6 (without CBAM/BiRepGFPN):**

```python
# Train with standard YOLOv6s
!python tools/train.py \
    --batch 32 \
    --conf configs/yolov6s.py \
    --data data/disease.yaml \
    --epochs 200 \
    --device 0 \
    --name tomato_disease \
    --pretrain weights/yolov6s.pt
```

**Stop here if using standard model!**

---

## Cell 6-8: OPTION - Add Enhanced Architecture (Type: Code)

**Only run these if you want CBAM + BiRepGFPN:**

For the enhanced version, **copy cells 2-4 from `kaggle_training_code.py`**:
- Cell 2: CBAM module creation
- Cell 3: Backbone enhancement
- Cell 4: BiRepGFPN neck

(These are too long to include here - use the full code file)

---

## Cell 9: Train Enhanced Model (Type: Code)

**Only if you added enhanced architecture:**

```python
# Train with enhanced model
!python tools/train.py \
    --batch 32 \
    --conf configs/yolov6s_disease_detection.py \
    --data data/disease.yaml \
    --epochs 200 \
    --device 0 \
    --name tomato_disease_enhanced \
    --workers 8
```

---

## Cell 10: View Results (Type: Code)

```python
# Plot training curves
import pandas as pd
import matplotlib.pyplot as plt

results_file = 'runs/train/tomato_disease/results.txt'
df = pd.read_csv(results_file, delim_whitespace=True)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

# Losses
ax1.plot(df['epoch'], df['train/box_loss'], label='Box Loss')
ax1.plot(df['epoch'], df['train/cls_loss'], label='Class Loss')
ax1.set_title('Training Loss')
ax1.legend()
ax1.grid(True)

# mAP
ax2.plot(df['epoch'], df['metrics/mAP_0.5'], label='mAP@0.5', linewidth=2)
ax2.plot(df['epoch'], df['metrics/mAP_0.5:0.95'], label='mAP@0.5:0.95', linewidth=2)
ax2.set_title('Validation mAP')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig('results.png', dpi=150)
plt.show()

print(f"\\nBest mAP@0.5:0.95: {df['metrics/mAP_0.5:0.95'].max():.4f}")
```

---

## Cell 11: Package Results (Type: Code)

```python
# Package everything for download
import shutil

os.makedirs('/kaggle/working/results', exist_ok=True)

# Copy weights
shutil.copytree(
    'runs/train/tomato_disease/weights',
    '/kaggle/working/results/weights',
    dirs_exist_ok=True
)

# Copy logs and plots
shutil.copy('runs/train/tomato_disease/results.txt', '/kaggle/working/results/')
if os.path.exists('results.png'):
    shutil.copy('results.png', '/kaggle/working/results/')

# Create zip
shutil.make_archive('/kaggle/working/yolov6_trained_model', 'zip', '/kaggle/working/results')

print("✅ Results packaged!")
print("📥 Download: yolov6_trained_model.zip from Output tab")
```

---

## 🎯 RECOMMENDED WORKFLOW

### First Time (Quick Test - 15 minutes):
1. Run Cells 1-5 (standard model)
2. In Cell 5, change `--epochs 200` to `--epochs 5`
3. Verify everything works

### Full Training (2-4 hours):
1. If test worked, change back to `--epochs 200`
2. Run again OR
3. Add enhanced architecture (Cells 6-9) for better performance

---

## 📝 Notes

- **GPU Required**: Settings → Accelerator → GPU T4 or P100
- **Batch Size**: Reduce to 16 or 8 if out of memory
- **Dataset Name**: Update in Cell 2!
- **Monitor**: Check Console tab for progress
- **Results**: Download from Output tab when complete

---

## 🚀 Quick Start Checklist

- [ ] Enable GPU in Settings
- [ ] Upload dataset to Kaggle
- [ ] Add dataset to notebook
- [ ] Update dataset_name in Cell 2
- [ ] Run Cell 1 (setup)
- [ ] Run Cell 2 (link dataset)
- [ ] Run Cell 3 (weights)
- [ ] Run Cell 4 (config)
- [ ] Run Cell 5 (train) with --epochs 5 first
- [ ] Check results in Cell 10
- [ ] If good, re-run with --epochs 200
- [ ] Package and download results (Cell 11)

---

**For the complete enhanced version with CBAM and BiRepGFPN, use the full `kaggle_training_code.py` file!**


