# YOLOv6s Enhanced Model for Disease Detection - Fine-tuning Configuration
#
# This configuration is designed for fine-tuning the enhanced YOLOv6 model
# on custom disease detection datasets (e.g., tomato leaf diseases).
#
# Usage:
#   python tools/train.py --batch 32 --conf configs/yolov6s_disease_detection_finetune.py \
#                         --data data/disease_dataset.yaml --epochs 300 --device 0

model = dict(
    type='YOLOv6s_Disease',
    pretrained='weights/yolov6s.pt',  # Load pretrained YOLOv6s weights for transfer learning
    depth_multiple=0.33,
    width_multiple=0.50,
    
    # Enhanced backbone with CBAM attention
    backbone=dict(
        type='CSPBepBackboneCBAM',  # CBAM-enhanced backbone
        num_repeats=[1, 6, 12, 18, 6],
        out_channels=[64, 128, 256, 512, 1024],
        fuse_P2=True,  # Enable P2 feature map for small disease lesion detection
        cspsppf=True,
        cbam_reduction=16,  # CBAM channel reduction ratio
        stage_block_type="BepC3",
        csp_e=0.5  # CSP expansion ratio
    ),
    
    # BiRepGFPN neck with P2 support
    neck=dict(
        type='BiRepGFPN',  # Enhanced feature fusion with P2
        num_repeats=[12, 12, 12, 12],
        out_channels=[256, 128, 128, 256, 256, 512],
    ),
    
    # Detection head configuration
    head=dict(
        type='EffiDeHead',
        in_channels=[128, 256, 512],
        num_layers=3,
        begin_indices=24,
        anchors=3,
        anchors_init=[
            [10, 13, 19, 19, 33, 23],      # Optimized for small disease spots
            [30, 61, 59, 59, 59, 119],     # Medium-sized lesions
            [116, 90, 185, 185, 373, 326]  # Large affected areas
        ],
        out_indices=[17, 20, 23],
        strides=[8, 16, 32],
        atss_warmup_epoch=4,  # ATSS warmup for better anchor assignment
        iou_type='giou',
        use_dfl=False,
        reg_max=0,
        distill_weight={
            'class': 1.0,
            'dfl': 1.0,
        },
    )
)

# Fine-tuning optimizer settings
solver = dict(
    optim='SGD',
    lr_scheduler='Cosine',
    lr0=0.01,           # Learning rate for fine-tuning (lower than from-scratch training)
    lrf=0.01,           # Final learning rate factor
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3.0,
    warmup_momentum=0.8,
    warmup_bias_lr=0.1
)

# Data augmentation for disease detection (moderate augmentation for fine-tuning)
data_aug = dict(
    hsv_h=0.015,        # Minimal hue change to preserve disease color characteristics
    hsv_s=0.7,          # Saturation variation for different lighting conditions
    hsv_v=0.4,          # Brightness variation
    degrees=10.0,       # Small rotation (leaves can be at various angles)
    translate=0.1,      # Slight translation
    scale=0.5,          # Scale variation (diseases appear at various sizes)
    shear=0.0,          # No shear to preserve natural leaf shape
    flipud=0.0,         # No vertical flip (preserve natural orientation)
    fliplr=0.5,         # Horizontal flip (symmetric augmentation)
    mosaic=1.0,         # Mosaic for context diversity
    mixup=0.0,          # No mixup to maintain disease integrity
)

