# YOLOv6s Enhanced Model for Disease Detection
# 
# This configuration implements architectural enhancements for tomato leaf disease detection:
# 1. CBAM (Convolutional Block Attention Module) integrated into backbone
# 2. BiRepGFPN neck with P2 feature map support for better small lesion detection
#
# Reference: Wang et al. (2024)

model = dict(
    type='YOLOv6s_Disease',
    pretrained=None,  # Set to path of pretrained weights if available
    depth_multiple=0.33,
    width_multiple=0.50,
    
    # Enhanced backbone with CBAM attention
    backbone=dict(
        type='CSPBepBackboneCBAM',  # CBAM-enhanced backbone
        num_repeats=[1, 6, 12, 18, 6],
        out_channels=[64, 128, 256, 512, 1024],
        fuse_P2=True,  # Enable P2 feature map (critical for BiRepGFPN)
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
        # Note: With P2 enabled, backbone outputs 4 feature maps (P2, P3, P4, P5)
        # BiRepGFPN fuses P2 with P3 for better small object detection
    ),
    
    # Detection head configuration
    head=dict(
        type='EffiDeHead',
        in_channels=[128, 256, 512],  # Matches neck output channels
        num_layers=3,
        begin_indices=24,
        anchors=3,
        anchors_init=[
            [10, 13, 19, 19, 33, 23],      # Small objects (diseases on leaves)
            [30, 61, 59, 59, 59, 119],     # Medium objects
            [116, 90, 185, 185, 373, 326]  # Large objects
        ],
        out_indices=[17, 20, 23],
        strides=[8, 16, 32],
        atss_warmup_epoch=0,
        iou_type='giou',
        use_dfl=False,  # Set to True if using distillation
        reg_max=0,      # Set to 16 if using distillation
        distill_weight={
            'class': 1.0,
            'dfl': 1.0,
        },
    )
)

# Optimizer settings - optimized for disease detection fine-tuning
solver = dict(
    optim='SGD',
    lr_scheduler='Cosine',
    lr0=0.01,           # Initial learning rate (slightly higher for fine-tuning)
    lrf=0.01,           # Final learning rate factor
    momentum=0.937,     # SGD momentum
    weight_decay=0.0005,  # L2 regularization
    warmup_epochs=3.0,  # Warmup period
    warmup_momentum=0.8,
    warmup_bias_lr=0.1
)

# Data augmentation settings - tailored for plant disease detection
data_aug = dict(
    hsv_h=0.015,        # Hue augmentation (reduced for leaf color consistency)
    hsv_s=0.7,          # Saturation augmentation
    hsv_v=0.4,          # Value/brightness augmentation
    degrees=10.0,       # Rotation augmentation (reduced to preserve leaf orientation)
    translate=0.1,      # Translation augmentation
    scale=0.5,          # Scale augmentation (important for varying disease sizes)
    shear=0.0,          # No shear (preserve leaf shape)
    flipud=0.0,         # No vertical flip (leaves have natural orientation)
    fliplr=0.5,         # Horizontal flip (leaves can be mirrored)
    mosaic=1.0,         # Mosaic augmentation (helps with varied backgrounds)
    mixup=0.0,          # No mixup (preserve disease clarity)
)

