# Enhanced YOLOv6 for Disease Detection

## Overview

This implementation provides architectural enhancements to the YOLOv6 object detection model specifically designed for tomato leaf disease detection in complex environments. The modifications are based on research by Wang et al. (2024) and include:

1. **CBAM Integration** - Convolutional Block Attention Module added to the backbone
2. **BiRepGFPN** - Multi-scale feature fusion with P2 support for better small object detection

---

## Architecture Modifications

### 1. Backbone Enhancement: CBAM Integration

The **Convolutional Block Attention Module (CBAM)** is integrated into the backbone feature extraction network to enhance the model's ability to focus on relevant features.

#### Key Components:

**Channel Attention Module:**
- Uses global average pooling and max pooling
- 3-layer MLP for channel-wise feature refinement
- Formula: `M_c(F) = σ(MLP(AvgPool(F)) + MLP(MaxPool(F)))`

**Spatial Attention Module:**
- Applies channel-wise pooling (average and max)
- 7×7 convolution for spatial feature refinement  
- Formula: `M_s(F') = σ(conv_7×7([AvgPool(F'); MaxPool(F')]))`

#### Implementation:
- CBAM modules are placed after **three CSPRepBlocks** (ERBlock_2, ERBlock_3, ERBlock_4)
- Default channel reduction ratio: 16
- Located in: `yolov6/layers/cbam.py`

### 2. Feature Fusion: BiRepGFPN

The **Multi-Scale Reparameterization Generalized Feature Fusion Module (BiRepGFPN)** replaces the traditional PAFPN to enable better multi-scale feature aggregation.

#### Key Features:

- **P2 Feature Map Support**: Captures 4× downsampled features for small lesion detection
- **Enhanced Fusion**: P2 is downsampled and fused with P3 for improved localization
- **Multi-scale Integration**: Efficiently combines shallow spatial information (P2) with deep semantic information (P5)

#### Implementation:
- Located in: `yolov6/models/reppan.py`
- Supports both P2-enabled (4 feature maps) and standard (3 feature maps) modes
- Uses BiFusion blocks for adaptive feature aggregation

---

## File Structure

```
YOLOv6/
├── yolov6/
│   ├── layers/
│   │   └── cbam.py                    # CBAM attention module
│   ├── models/
│   │   ├── efficientrep.py            # Enhanced backbone (CSPBepBackboneCBAM)
│   │   ├── reppan.py                  # BiRepGFPN neck
│   │   └── yolo.py                    # Model builder (updated)
│   └── ...
├── configs/
│   ├── yolov6s_disease_detection.py           # Training from scratch config
│   └── yolov6s_disease_detection_finetune.py  # Fine-tuning config
├── data/
│   └── disease_dataset.yaml           # Dataset configuration template
├── test_enhanced_model.py             # Model validation script
└── ENHANCED_MODEL_README.md           # This file
```

---

## Quick Start

### 1. Prepare Your Dataset

Organize your disease detection dataset in YOLO format:

```
datasets/disease_detection/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

Update `data/disease_dataset.yaml` with:
- Correct paths to your dataset
- Number of classes (`nc`)
- Class names (disease types)

### 2. Validate the Model

Test that the enhanced architecture works correctly:

```bash
python test_enhanced_model.py
```

This will:
- Load the configuration
- Build the enhanced model
- Test forward pass
- Report model statistics
- Verify CBAM integration

### 3. Training

#### Option A: Train from Scratch

```bash
python tools/train.py \
    --batch 32 \
    --conf configs/yolov6s_disease_detection.py \
    --data data/disease_dataset.yaml \
    --epochs 300 \
    --device 0 \
    --name disease_detection_scratch
```

#### Option B: Fine-tune from Pretrained Weights

```bash
# First, download pretrained YOLOv6s weights
mkdir -p weights
cd weights
wget https://github.com/meituan/YOLOv6/releases/download/0.4.0/yolov6s.pt
cd ..

# Fine-tune the model
python tools/train.py \
    --batch 32 \
    --conf configs/yolov6s_disease_detection_finetune.py \
    --data data/disease_dataset.yaml \
    --epochs 200 \
    --device 0 \
    --name disease_detection_finetune
```

### 4. Evaluation

```bash
python tools/eval.py \
    --data data/disease_dataset.yaml \
    --batch 32 \
    --weights runs/train/disease_detection_finetune/weights/best_ckpt.pt \
    --task val \
    --device 0
```

### 5. Inference

```bash
# Single image
python tools/infer.py \
    --weights runs/train/disease_detection_finetune/weights/best_ckpt.pt \
    --source path/to/test/image.jpg \
    --device 0

# Directory of images
python tools/infer.py \
    --weights runs/train/disease_detection_finetune/weights/best_ckpt.pt \
    --source path/to/test/images/ \
    --device 0

# Video
python tools/infer.py \
    --weights runs/train/disease_detection_finetune/weights/best_ckpt.pt \
    --source path/to/video.mp4 \
    --device 0
```

---

## Configuration Details

### Model Architecture Configuration

#### CSPBepBackboneCBAM (Backbone)

```python
backbone=dict(
    type='CSPBepBackboneCBAM',        # CBAM-enhanced backbone
    num_repeats=[1, 6, 12, 18, 6],    # Number of repeats per stage
    out_channels=[64, 128, 256, 512, 1024],  # Output channels per stage
    fuse_P2=True,                     # Enable P2 feature map
    cspsppf=True,                     # Use CSP-SPPF
    cbam_reduction=16,                # CBAM channel reduction ratio
    stage_block_type="BepC3",         # CSP block type
    csp_e=0.5                         # CSP expansion ratio
)
```

#### BiRepGFPN (Neck)

```python
neck=dict(
    type='BiRepGFPN',                 # Enhanced feature fusion
    num_repeats=[12, 12, 12, 12],     # Number of repeats per stage
    out_channels=[256, 128, 128, 256, 256, 512]  # Output channels
)
```

### Training Hyperparameters

**Optimizer Settings:**
- Optimizer: SGD
- Learning rate: 0.01 (fine-tuning) / 0.0032 (from scratch)
- Momentum: 0.937
- Weight decay: 0.0005
- Warmup epochs: 3

**Data Augmentation (Disease-Specific):**
- HSV-H: 0.015 (minimal to preserve disease colors)
- HSV-S: 0.7
- HSV-V: 0.4
- Rotation: ±10° (preserve leaf orientation)
- Scale: 0.5 (important for varying disease sizes)
- Horizontal flip: 0.5
- No vertical flip (natural orientation)
- Mosaic: 1.0
- No mixup (preserve disease integrity)

---

## Model Components Reference

### 1. CBAM Module

**File:** `yolov6/layers/cbam.py`

**Classes:**
- `ChannelAttention`: Channel-wise attention mechanism
- `SpatialAttention`: Spatial attention mechanism  
- `CBAM`: Combined CBAM module

**Usage:**
```python
from yolov6.layers.cbam import CBAM

# Create CBAM module
cbam = CBAM(in_channels=256, reduction_ratio=16, kernel_size=7)

# Apply attention
output = cbam(input_features)
```

### 2. CSPBepBackboneCBAM

**File:** `yolov6/models/efficientrep.py`

**Key Features:**
- CBAM after ERBlock_2, ERBlock_3, ERBlock_4
- P2 feature map support (4× downsampled)
- Compatible with existing YOLOv6 infrastructure

**Output:**
- With P2: `(P2, P3, P4, P5)` - 4 feature maps
- Without P2: `(P3, P4, P5)` - 3 feature maps

### 3. BiRepGFPN

**File:** `yolov6/models/reppan.py`

**Key Features:**
- P2 downsampling and fusion with P3
- BiFusion for multi-scale aggregation
- Compatible with both P2-enabled and standard backbones

**Output:**
- Detection features: `[P3_out, P4_out, P5_out]`

---

## Performance Considerations

### Model Size and Speed

The enhanced model introduces:
- **CBAM modules**: ~3-5% parameter increase
- **P2 feature support**: Minimal additional computation
- **BiRepGFPN**: Similar to RepBiFPANNeck

**Expected Performance:**
- Slightly increased memory usage (~10-15%)
- Marginal speed reduction (~5-10%)
- Significant accuracy improvement on small objects

### GPU Memory Requirements

Recommended GPU memory for different batch sizes (640×640 input):

| Batch Size | GPU Memory | Recommended GPU |
|------------|------------|-----------------|
| 8          | ~6 GB      | RTX 3060 / P100 |
| 16         | ~10 GB     | RTX 3080 / V100 |
| 32         | ~18 GB     | RTX 3090 / A100 |
| 64         | ~32 GB     | A100 (40GB)     |

---

## Troubleshooting

### Common Issues

**1. Model fails to load:**
```
AttributeError: module 'yolov6.models.efficientrep' has no attribute 'CSPBepBackboneCBAM'
```
**Solution:** Ensure all files are properly imported. Run:
```bash
python test_enhanced_model.py
```

**2. CUDA out of memory:**
```
RuntimeError: CUDA out of memory
```
**Solution:** Reduce batch size or image size:
```bash
python tools/train.py --batch 16 --img-size 416 ...
```

**3. P2 feature dimension mismatch:**
```
RuntimeError: Sizes of tensors must match
```
**Solution:** Ensure `fuse_P2=True` in backbone config when using BiRepGFPN.

### Validation Checklist

- [ ] Python 3.7+ installed
- [ ] PyTorch 1.10+ with CUDA support
- [ ] Dataset in correct YOLO format
- [ ] Configuration file paths are correct
- [ ] Sufficient GPU memory available
- [ ] test_enhanced_model.py passes

---

## Customization

### Adjusting CBAM Reduction Ratio

For different model sizes, adjust the CBAM reduction ratio:

```python
backbone=dict(
    ...
    cbam_reduction=8,   # More parameters, better attention (for large models)
    cbam_reduction=16,  # Default (balanced)
    cbam_reduction=32,  # Fewer parameters (for small models)
)
```

### Disabling P2 Features

If you don't need P2 features (for faster inference):

```python
backbone=dict(
    ...
    fuse_P2=False,  # Disable P2
)
neck=dict(
    type='RepBiFPANNeck',  # Use standard neck instead of BiRepGFPN
    ...
)
```

### Using Different Model Sizes

The architecture works with all YOLOv6 sizes:
- YOLOv6-N: `depth_multiple=0.33, width_multiple=0.25`
- YOLOv6-S: `depth_multiple=0.33, width_multiple=0.50` (default)
- YOLOv6-M: `depth_multiple=0.60, width_multiple=0.75`
- YOLOv6-L: `depth_multiple=1.0, width_multiple=1.0`

---

## Citation

If you use this enhanced architecture in your research, please cite:

```bibtex
@article{wang2024tomato,
  title={Tomato Leaf Disease Detection using Enhanced YOLOv6 with CBAM and BiRepGFPN},
  author={Wang, et al.},
  year={2024}
}

@article{li2022yolov6,
  title={YOLOv6: A Single-Stage Object Detection Framework for Industrial Applications},
  author={Li, Chuyi and Li, Lulu and Jiang, Hongliang and Weng, Kaiheng and others},
  journal={arXiv preprint arXiv:2209.02976},
  year={2022}
}
```

---

## License

This implementation follows the original YOLOv6 license (GPL-3.0).

---

## Support

For issues and questions:
1. Check the [Troubleshooting](#troubleshooting) section
2. Run `python test_enhanced_model.py` to validate setup
3. Refer to the original [YOLOv6 documentation](https://github.com/meituan/YOLOv6)
4. Check YOLOv6 [FAQ](https://github.com/meituan/YOLOv6/wiki/FAQ)

---

## Acknowledgments

- Original YOLOv6 implementation by Meituan
- CBAM: Sanghyun Woo, et al. (2018)
- Wang et al. (2024) for the architectural enhancements specification

