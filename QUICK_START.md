# Quick Start Guide - Enhanced YOLOv6 for Disease Detection

## 🚀 5-Minute Setup

### Step 1: Validate the Implementation

```bash
python test_enhanced_model.py
```

**Expected Output:**
```
✓ Configuration loaded successfully
✓ Model built successfully  
✓ Forward pass successful
✓ Found 3 CBAM modules
✓ All tests passed successfully!
```

---

### Step 2: Prepare Your Dataset

Create your dataset directory structure:

```bash
mkdir -p datasets/disease_detection/images/{train,val,test}
mkdir -p datasets/disease_detection/labels/{train,val,test}
```

Place your:
- **Images** in `datasets/disease_detection/images/train|val|test/`
- **Labels** (YOLO format `.txt`) in `datasets/disease_detection/labels/train|val|test/`

Update `data/disease_dataset.yaml`:
```yaml
train: ./datasets/disease_detection/images/train
val: ./datasets/disease_detection/images/val

nc: 10  # Your number of disease classes

names: ['healthy', 'disease1', 'disease2', ...]  # Your class names
```

---

### Step 3: Download Pretrained Weights (Optional but Recommended)

```bash
mkdir -p weights
cd weights
wget https://github.com/meituan/YOLOv6/releases/download/0.4.0/yolov6s.pt
cd ..
```

---

### Step 4: Start Training

**Option A: Fine-tune (Recommended)**
```bash
python tools/train.py \
    --batch 32 \
    --conf configs/yolov6s_disease_detection_finetune.py \
    --data data/disease_dataset.yaml \
    --epochs 200 \
    --device 0 \
    --name my_disease_model
```

**Option B: Train from Scratch**
```bash
python tools/train.py \
    --batch 32 \
    --conf configs/yolov6s_disease_detection.py \
    --data data/disease_dataset.yaml \
    --epochs 300 \
    --device 0 \
    --name my_disease_model
```

---

### Step 5: Monitor Training

Training outputs will be saved to:
```
runs/train/my_disease_model/
├── weights/
│   ├── best_ckpt.pt       # Best model
│   └── last_ckpt.pt       # Latest checkpoint
├── events.out.tfevents.*  # TensorBoard logs
└── args.yaml              # Training config
```

**View with TensorBoard:**
```bash
tensorboard --logdir runs/train
```

---

### Step 6: Evaluate

```bash
python tools/eval.py \
    --data data/disease_dataset.yaml \
    --weights runs/train/my_disease_model/weights/best_ckpt.pt \
    --task val \
    --device 0 \
    --verbose
```

---

### Step 7: Run Inference

**Single Image:**
```bash
python tools/infer.py \
    --weights runs/train/my_disease_model/weights/best_ckpt.pt \
    --source path/to/test_image.jpg \
    --device 0
```

**Folder of Images:**
```bash
python tools/infer.py \
    --weights runs/train/my_disease_model/weights/best_ckpt.pt \
    --source datasets/disease_detection/images/test/ \
    --device 0 \
    --save-dir results
```

Results will be saved to: `runs/inference/exp/`

---

## 📋 Label Format

YOLO format (one `.txt` file per image):
```
<class_id> <x_center> <y_center> <width> <height>
```

Example (`image001.txt`):
```
0 0.716797 0.395833 0.216406 0.147222
2 0.687109 0.379167 0.255469 0.158333
```

- All coordinates normalized to [0, 1]
- `class_id` is 0-indexed
- `x_center, y_center` is the center of bounding box
- `width, height` is the size of bounding box

---

## 🎯 Key Configuration Parameters

### For Small Diseases (Adjust if needed)

In `configs/yolov6s_disease_detection_finetune.py`:

```python
# Increase CBAM attention strength
backbone=dict(
    cbam_reduction=8,  # More parameters, stronger attention (default: 16)
    ...
)

# Adjust anchor sizes for your disease sizes
head=dict(
    anchors_init=[
        [8, 10, 16, 16, 28, 20],       # Smaller anchors for tiny diseases
        [30, 61, 59, 59, 59, 119],     # Medium
        [116, 90, 185, 185, 373, 326]  # Large
    ],
    ...
)

# Reduce image size if diseases are small
# In training command: --img-size 416
```

---

## 🔍 Troubleshooting

### Issue: CUDA Out of Memory

```bash
# Reduce batch size
python tools/train.py --batch 16 ...

# Or reduce image size
python tools/train.py --img-size 416 ...
```

### Issue: Low mAP

1. Train longer (--epochs 300)
2. Increase data augmentation
3. Check label quality
4. Use fine-tuning instead of training from scratch
5. Adjust learning rate: `lr0=0.005` in config

### Issue: Model Not Found

```bash
# Ensure you're in YOLOv6 root directory
cd YOLOv6/
python test_enhanced_model.py
```

---

## 📊 Expected Training Time

| Dataset Size | GPU | Batch Size | Time/Epoch | Total (200 epochs) |
|--------------|-----|------------|------------|--------------------|
| 1,000 images | RTX 3060 | 16 | ~2 min | ~6.5 hours |
| 5,000 images | RTX 3080 | 32 | ~5 min | ~16 hours |
| 10,000 images | RTX 3090 | 32 | ~8 min | ~26 hours |

---

## 🎓 Best Practices

1. **Start with Fine-tuning**: Use pretrained weights for better results
2. **Use P2 Features**: Keep `fuse_P2=True` for small disease detection
3. **Monitor Training**: Check TensorBoard regularly
4. **Save Checkpoints**: Training saves best and last checkpoints automatically
5. **Test Early**: Run evaluation every 20 epochs to catch issues
6. **Data Quality**: Clean labels > more data
7. **Augmentation**: Keep disease-specific settings (no vertical flip, minimal hue change)

---

## 📁 Important Files

| File | Purpose |
|------|---------|
| `test_enhanced_model.py` | Validate installation |
| `configs/yolov6s_disease_detection_finetune.py` | Main training config |
| `data/disease_dataset.yaml` | Dataset paths and classes |
| `ENHANCED_MODEL_README.md` | Full documentation |
| `IMPLEMENTATION_SUMMARY.md` | Technical details |

---

## 🆘 Getting Help

1. **Read the docs**: `ENHANCED_MODEL_README.md`
2. **Check implementation**: `IMPLEMENTATION_SUMMARY.md`
3. **Run tests**: `python test_enhanced_model.py`
4. **Original YOLOv6**: https://github.com/meituan/YOLOv6
5. **YOLOv6 FAQ**: https://github.com/meituan/YOLOv6/wiki/FAQ

---

## ✅ Pre-Flight Checklist

Before training, verify:

- [ ] `python test_enhanced_model.py` passes
- [ ] Dataset organized in YOLO format
- [ ] `data/disease_dataset.yaml` updated with correct paths and classes
- [ ] Pretrained weights downloaded (if fine-tuning)
- [ ] GPU available and CUDA working: `python -c "import torch; print(torch.cuda.is_available())"`
- [ ] Sufficient disk space (~5GB for training outputs)

---

**Ready to train? Run the command from Step 4 above! 🚀**

For detailed information, see `ENHANCED_MODEL_README.md`

