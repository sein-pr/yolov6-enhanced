"""
YOLOv6 Enhanced Model Training on Kaggle
Copy this code into your Kaggle notebook cells
"""

# =============================================================================
# CELL 1: Setup and Installation
# =============================================================================
print("=" * 80)
print("Setting up YOLOv6 Enhanced Model Training Environment")
print("=" * 80)

# Clone the YOLOv6 repository
!git clone https://github.com/meituan/YOLOv6.git
%cd YOLOv6

# Install dependencies
print("\n📦 Installing required packages...")
!pip install -q torch torchvision torchaudio
!pip install -q -r requirements.txt

print("✅ Installation complete!")

# =============================================================================
# CELL 2: Copy Enhanced Model Files
# =============================================================================
print("\n" + "=" * 80)
print("Creating Enhanced Model Architecture Files")
print("=" * 80)

# Create CBAM module
print("\n📝 Creating CBAM module...")
cbam_code = '''import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelAttention(nn.Module):
    def __init__(self, channel, reduction_ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # Three-layer MLP
        self.mlp = nn.Sequential(
            nn.Conv2d(channel, channel // reduction_ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction_ratio, channel // reduction_ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction_ratio, channel, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out = torch.max(x, dim=1, keepdim=True)[0]
        x_cat = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(x_cat)
        return self.sigmoid(out)

class CBAM(nn.Module):
    def __init__(self, channel, reduction_ratio=16, kernel_size=7):
        super().__init__()
        self.channel_attention = ChannelAttention(channel, reduction_ratio)
        self.spatial_attention = SpatialAttention(kernel_size)
    
    def forward(self, x):
        out = x * self.channel_attention(x)
        out = out * self.spatial_attention(out)
        return out
'''

with open('yolov6/layers/cbam.py', 'w') as f:
    f.write(cbam_code)
print("✅ CBAM module created")

# =============================================================================
# CELL 3: Add CBAM to Backbone
# =============================================================================
print("\n📝 Enhancing backbone with CBAM...")

# Read the existing efficientrep.py
with open('yolov6/models/efficientrep.py', 'r') as f:
    efficientrep_content = f.read()

# Add CBAM import if not present
if 'from yolov6.layers.cbam import CBAM' not in efficientrep_content:
    import_section = efficientrep_content.split('\n')
    # Find where to insert the import (after other imports)
    insert_idx = 0
    for i, line in enumerate(import_section):
        if line.startswith('from yolov6.layers'):
            insert_idx = i + 1
    import_section.insert(insert_idx, 'from yolov6.layers.cbam import CBAM')
    efficientrep_content = '\n'.join(import_section)
    
    with open('yolov6/models/efficientrep.py', 'w') as f:
        f.write(efficientrep_content)

# Add CSPBepBackboneCBAM class
backbone_cbam_code = '''

class CSPBepBackboneCBAM(nn.Module):
    """CSP-Efficient Rep Backbone with CBAM attention for disease detection"""
    
    def __init__(
        self,
        in_channels=3,
        channels_list=None,
        num_repeats=None,
        block=BepC3,
        csp_e=float(1)/2,
        fuse_P2=True,
        cspsppf=True,
        cbam_reduction=16
    ):
        super().__init__()
        assert channels_list is not None
        assert num_repeats is not None
        self.fuse_P2 = fuse_P2

        self.stem = RepVGGBlock(
            in_channels=in_channels,
            out_channels=channels_list[0],
            kernel_size=3,
            stride=2
        )

        self.ERBlock_2 = nn.Sequential(
            RepVGGBlock(
                in_channels=channels_list[0],
                out_channels=channels_list[1],
                kernel_size=3,
                stride=2
            ),
            block(
                in_channels=channels_list[1],
                out_channels=channels_list[1],
                n=num_repeats[1],
                e=csp_e,
                block=MBLABlock if block==CSPC3 else RepVGGBlock
            )
        )
        self.cbam_2 = CBAM(channels_list[1], cbam_reduction)

        self.ERBlock_3 = nn.Sequential(
            RepVGGBlock(
                in_channels=channels_list[1],
                out_channels=channels_list[2],
                kernel_size=3,
                stride=2
            ),
            block(
                in_channels=channels_list[2],
                out_channels=channels_list[2],
                n=num_repeats[2],
                e=csp_e,
                block=MBLABlock if block==CSPC3 else RepVGGBlock
            )
        )
        self.cbam_3 = CBAM(channels_list[2], cbam_reduction)

        self.ERBlock_4 = nn.Sequential(
            RepVGGBlock(
                in_channels=channels_list[2],
                out_channels=channels_list[3],
                kernel_size=3,
                stride=2
            ),
            block(
                in_channels=channels_list[3],
                out_channels=channels_list[3],
                n=num_repeats[3],
                e=csp_e,
                block=MBLABlock if block==CSPC3 else RepVGGBlock
            )
        )
        self.cbam_4 = CBAM(channels_list[3], cbam_reduction)

        channel_merge_layer = SPPF if block==CSPC3 else SimCSPSPPF
        if cspsppf:
            channel_merge_layer = SimCSPSPPF

        self.ERBlock_5 = nn.Sequential(
            RepVGGBlock(
                in_channels=channels_list[3],
                out_channels=channels_list[4],
                kernel_size=3,
                stride=2
            ),
            block(
                in_channels=channels_list[4],
                out_channels=channels_list[4],
                n=num_repeats[4],
                e=csp_e,
                block=MBLABlock if block==CSPC3 else RepVGGBlock
            ),
            channel_merge_layer(
                in_channels=channels_list[4],
                out_channels=channels_list[4],
                kernel_size=5
            )
        )

    def forward(self, x):
        outputs = []
        x = self.stem(x)
        
        x = self.ERBlock_2(x)
        x = self.cbam_2(x)
        if self.fuse_P2:
            outputs.append(x)
        
        x = self.ERBlock_3(x)
        x = self.cbam_3(x)
        outputs.append(x)
        
        x = self.ERBlock_4(x)
        x = self.cbam_4(x)
        outputs.append(x)
        
        x = self.ERBlock_5(x)
        outputs.append(x)
        
        return tuple(outputs)
'''

# Append the new class to the file
with open('yolov6/models/efficientrep.py', 'a') as f:
    f.write(backbone_cbam_code)

print("✅ Enhanced backbone created")

# =============================================================================
# CELL 4: Add BiRepGFPN to Neck
# =============================================================================
print("\n📝 Adding BiRepGFPN neck...")

birepgfpn_code = '''

class BiRepGFPN(nn.Module):
    """Bi-directional RepGFPN with P2 feature fusion for small object detection"""
    
    def __init__(
        self,
        channels_list=None,
        num_repeats=None,
        block=RepBlock,
    ):
        super().__init__()
        assert channels_list is not None
        assert num_repeats is not None
        
        # channels_list = [P2_channels, P3_channels, P4_channels, P5_channels]
        # For YOLOv6s with P2: [64, 128, 256, 512]
        
        # Top-down path
        self.reduce_layer0 = ConvBNReLU(
            in_channels=channels_list[3],
            out_channels=channels_list[2]//2,
            kernel_size=1,
            stride=1
        )
        
        self.Bifusion0 = BiFusion(
            in_channels=[channels_list[2], channels_list[2]//2],
            out_channels=channels_list[2]//2
        )
        
        self.Rep_p4 = block(
            in_channels=channels_list[2]//2,
            out_channels=channels_list[2]//2,
            n=num_repeats[3]
        )
        
        self.reduce_layer1 = ConvBNReLU(
            in_channels=channels_list[2]//2,
            out_channels=channels_list[1]//2,
            kernel_size=1,
            stride=1
        )
        
        self.Bifusion1 = BiFusion(
            in_channels=[channels_list[1], channels_list[1]//2],
            out_channels=channels_list[1]//2
        )
        
        self.Rep_p3 = block(
            in_channels=channels_list[1]//2,
            out_channels=channels_list[1]//2,
            n=num_repeats[2]
        )
        
        # P2 downsampling for fusion with P3
        self.downsample_p2 = ConvBNReLU(
            in_channels=channels_list[0],
            out_channels=channels_list[1]//2,
            kernel_size=3,
            stride=2
        )
        
        # Bottom-up path
        self.downsample2 = ConvBNReLU(
            in_channels=channels_list[1]//2,
            out_channels=channels_list[1]//2,
            kernel_size=3,
            stride=2
        )
        
        self.Rep_n3 = block(
            in_channels=channels_list[1],
            out_channels=channels_list[1],
            n=num_repeats[3]
        )
        
        self.downsample1 = ConvBNReLU(
            in_channels=channels_list[1],
            out_channels=channels_list[1],
            kernel_size=3,
            stride=2
        )
        
        self.Rep_n4 = block(
            in_channels=int(channels_list[1] + channels_list[2]//2),
            out_channels=channels_list[2],
            n=num_repeats[4]
        )
    
    def forward(self, inputs):
        if len(inputs) == 4:
            x_p2, x_p3, x_p4, x_p5 = inputs
            has_p2 = True
        else:
            x_p3, x_p4, x_p5 = inputs
            has_p2 = False
            x_p2 = None
        
        # Top-down
        fpn_out0 = self.reduce_layer0(x_p5)
        f_concat_layer0 = self.Bifusion0([x_p4, fpn_out0])
        f_out0 = self.Rep_p4(f_concat_layer0)
        
        fpn_out1 = self.reduce_layer1(f_out0)
        f_concat_layer1 = self.Bifusion1([x_p3, fpn_out1])
        pan_out2 = self.Rep_p3(f_concat_layer1)
        
        # Fuse P2 with P3 if available
        if has_p2 and x_p2 is not None:
            p2_down = self.downsample_p2(x_p2)
            pan_out2 = pan_out2 + p2_down
        
        # Bottom-up
        down_feat1 = self.downsample2(pan_out2)
        p_concat_layer1 = torch.cat([down_feat1, f_out0], axis=1)
        pan_out1 = self.Rep_n3(p_concat_layer1)
        
        down_feat0 = self.downsample1(pan_out1)
        p_concat_layer2 = torch.cat([down_feat0, fpn_out0], axis=1)
        pan_out0 = self.Rep_n4(p_concat_layer2)
        
        return [pan_out2, pan_out1, pan_out0]
'''

# Append BiRepGFPN to reppan.py
with open('yolov6/models/reppan.py', 'a') as f:
    f.write(birepgfpn_code)

print("✅ BiRepGFPN neck created")

# =============================================================================
# CELL 5: Setup Dataset
# =============================================================================
print("\n" + "=" * 80)
print("Setting Up Dataset")
print("=" * 80)

import os
import shutil

# Find your dataset in Kaggle's input directory
kaggle_input_dir = '/kaggle/input'
dataset_found = False

print("\n🔍 Searching for dataset in /kaggle/input...")
for item in os.listdir(kaggle_input_dir):
    item_path = os.path.join(kaggle_input_dir, item)
    if os.path.isdir(item_path):
        # Check if this directory contains your dataset structure
        if 'images' in os.listdir(item_path) or 'dataset' in item.lower():
            print(f"✅ Found dataset: {item}")
            dataset_source = item_path
            dataset_found = True
            break

if not dataset_found:
    print("⚠️  Dataset not found in standard location.")
    print("📋 Available directories in /kaggle/input:")
    for item in os.listdir(kaggle_input_dir):
        print(f"   - {item}")
    print("\n🔧 Please update the dataset path manually.")
    dataset_source = "/kaggle/input/YOUR-DATASET-NAME"  # UPDATE THIS

# Copy or link dataset to working directory
dataset_dest = '/kaggle/working/dataset'

if os.path.exists(f"{dataset_source}/images"):
    print(f"\n📂 Setting up dataset from: {dataset_source}")
    # Create symlink to save space
    if not os.path.exists(dataset_dest):
        os.symlink(dataset_source, dataset_dest)
    print("✅ Dataset linked successfully")
elif os.path.exists(f"{dataset_source}/dataset"):
    dataset_source = f"{dataset_source}/dataset"
    if not os.path.exists(dataset_dest):
        os.symlink(dataset_source, dataset_dest)
    print("✅ Dataset linked successfully")
else:
    print("❌ Could not find dataset structure. Please check your upload.")

# =============================================================================
# CELL 6: Create Configuration Files
# =============================================================================
print("\n" + "=" * 80)
print("Creating Configuration Files")
print("=" * 80)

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
with open('data/disease_dataset.yaml', 'w') as f:
    f.write(data_yaml)

print("✅ data/disease_dataset.yaml created")

# Create model config
model_config = '''model = dict(
    type='YOLOv6s_Disease',
    pretrained='./weights/yolov6s.pt',
    depth_multiple=0.33,
    width_multiple=0.50,
    backbone=dict(
        type='CSPBepBackboneCBAM',
        num_repeats=[1, 6, 12, 18, 6],
        out_channels=[64, 128, 256, 512, 1024],
        csp_e=0.5,
        fuse_P2=True,
        cbam_reduction=16,
    ),
    neck=dict(
        type='BiRepGFPN',
        num_repeats=[12, 12, 12, 12],
        out_channels=[64, 128, 256, 512],
    ),
    head=dict(
        type='EffiDeHead',
        in_channels=[128, 256, 512],
        num_layers=3,
        begin_indices=24,
        anchors=3,
        anchors_init=[[10,13, 16,30, 33,23],
                      [30,61, 62,45, 59,119],
                      [116,90, 156,198, 373,326]],
        out_indices=[17, 20, 23],
        strides=[8, 16, 32],
        atss_warmup_epoch=0,
        iou_type='giou',
        use_dfl=True,
        reg_max=16,
        distill_weight={
            'class': 1.0,
            'dfl': 1.0,
        },
    )
)

solver = dict(
    optim='SGD',
    lr_scheduler='Cosine',
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3.0,
    warmup_momentum=0.8,
    warmup_bias_lr=0.1
)

data_aug = dict(
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=0.0,
    translate=0.1,
    scale=0.5,
    shear=0.0,
    flipud=0.0,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.0,
)
'''

os.makedirs('configs', exist_ok=True)
with open('configs/yolov6s_disease_detection.py', 'w') as f:
    f.write(model_config)

print("✅ configs/yolov6s_disease_detection.py created")

# =============================================================================
# CELL 7: Download Pretrained Weights (Optional for Fine-tuning)
# =============================================================================
print("\n" + "=" * 80)
print("Downloading Pretrained Weights")
print("=" * 80)

os.makedirs('weights', exist_ok=True)

print("\n📥 Downloading YOLOv6s pretrained weights...")
!wget -q -O weights/yolov6s.pt https://github.com/meituan/YOLOv6/releases/download/0.4.0/yolov6s.pt

if os.path.exists('weights/yolov6s.pt'):
    print("✅ Pretrained weights downloaded")
else:
    print("⚠️  Could not download pretrained weights. Training from scratch...")

# =============================================================================
# CELL 8: Verify Setup
# =============================================================================
print("\n" + "=" * 80)
print("Verifying Setup")
print("=" * 80)

import torch
print(f"✅ PyTorch version: {torch.__version__}")
print(f"✅ CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"✅ CUDA version: {torch.version.cuda}")
    print(f"✅ GPU: {torch.cuda.get_device_name(0)}")

print("\n📂 Directory structure:")
!ls -la dataset/images/

print("\n📊 Dataset statistics:")
import glob
train_images = glob.glob('/kaggle/working/dataset/images/train/*.jpg') + glob.glob('/kaggle/working/dataset/images/train/*.png')
val_images = glob.glob('/kaggle/working/dataset/images/valid/*.jpg') + glob.glob('/kaggle/working/dataset/images/valid/*.png')
print(f"   Training images: {len(train_images)}")
print(f"   Validation images: {len(val_images)}")

# =============================================================================
# CELL 9: Start Training!
# =============================================================================
print("\n" + "=" * 80)
print("🚀 STARTING TRAINING")
print("=" * 80)

# Training command
# Adjust these parameters as needed:
# --batch: Batch size (reduce if OOM error: 32 → 16 → 8)
# --epochs: Number of epochs (200 for full training, 5 for testing)
# --device: GPU device (0 for first GPU)
# --workers: Number of data loading workers

!python tools/train.py \
    --batch 32 \
    --conf configs/yolov6s_disease_detection.py \
    --data data/disease_dataset.yaml \
    --epochs 200 \
    --device 0 \
    --name tomato_disease_enhanced \
    --workers 8 \
    --save_ckpt_on_last_n_epoch 20

# =============================================================================
# CELL 10: Evaluate Results
# =============================================================================
print("\n" + "=" * 80)
print("📊 Training Complete! Evaluating Results...")
print("=" * 80)

# Show training results
!ls -lh runs/train/tomato_disease_enhanced/weights/

print("\n📈 Training metrics:")
import pandas as pd
import matplotlib.pyplot as plt

# Plot training curves if results.txt exists
results_file = 'runs/train/tomato_disease_enhanced/results.txt'
if os.path.exists(results_file):
    df = pd.read_csv(results_file, delim_whitespace=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot loss curves
    axes[0, 0].plot(df['epoch'], df['train/box_loss'], label='Box Loss')
    axes[0, 0].plot(df['epoch'], df['train/cls_loss'], label='Class Loss')
    axes[0, 0].set_title('Training Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Plot mAP
    axes[0, 1].plot(df['epoch'], df['metrics/mAP_0.5'], label='mAP@0.5')
    axes[0, 1].plot(df['epoch'], df['metrics/mAP_0.5:0.95'], label='mAP@0.5:0.95')
    axes[0, 1].set_title('Validation mAP')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('mAP')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Plot precision and recall
    axes[1, 0].plot(df['epoch'], df['metrics/precision'], label='Precision')
    axes[1, 0].plot(df['epoch'], df['metrics/recall'], label='Recall')
    axes[1, 0].set_title('Precision & Recall')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Score')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Plot F1 score
    axes[1, 1].plot(df['epoch'], df['metrics/f1'], label='F1 Score')
    axes[1, 1].set_title('F1 Score')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('F1')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n✅ Training curves saved as 'training_results.png'")
else:
    print("⚠️  Results file not found")

# =============================================================================
# CELL 11: Test Inference
# =============================================================================
print("\n" + "=" * 80)
print("🔍 Testing Inference on Validation Images")
print("=" * 80)

# Run inference on some validation images
!python tools/infer.py \
    --weights runs/train/tomato_disease_enhanced/weights/best_ckpt.pt \
    --source dataset/images/valid \
    --yaml data/disease_dataset.yaml \
    --img-size 640 \
    --device 0 \
    --save-dir runs/inference/tomato_disease_enhanced

print("\n✅ Inference complete! Check runs/inference/tomato_disease_enhanced/")

# =============================================================================
# CELL 12: Package and Download Results
# =============================================================================
print("\n" + "=" * 80)
print("📦 Packaging Results for Download")
print("=" * 80)

import shutil

# Create a results package
os.makedirs('/kaggle/working/results_package', exist_ok=True)

# Copy weights
shutil.copytree(
    'runs/train/tomato_disease_enhanced/weights',
    '/kaggle/working/results_package/weights'
)

# Copy training logs
shutil.copy(
    'runs/train/tomato_disease_enhanced/results.txt',
    '/kaggle/working/results_package/training_results.txt'
)

# Copy config
shutil.copy(
    'configs/yolov6s_disease_detection.py',
    '/kaggle/working/results_package/model_config.py'
)

# Copy training curves
if os.path.exists('training_results.png'):
    shutil.copy('training_results.png', '/kaggle/working/results_package/')

# Copy some inference results
if os.path.exists('runs/inference/tomato_disease_enhanced'):
    os.makedirs('/kaggle/working/results_package/inference_samples', exist_ok=True)
    inference_images = glob.glob('runs/inference/tomato_disease_enhanced/*.jpg')[:10]
    for img in inference_images:
        shutil.copy(img, '/kaggle/working/results_package/inference_samples/')

# Create zip file
shutil.make_archive('/kaggle/working/yolov6_disease_detection_results', 'zip', '/kaggle/working/results_package')

print("\n✅ Results packaged!")
print("📥 Download: /kaggle/working/yolov6_disease_detection_results.zip")
print("\n📊 Package contents:")
!ls -lh /kaggle/working/results_package/

print("\n" + "=" * 80)
print("🎉 TRAINING COMPLETE!")
print("=" * 80)
print("\nYour trained model is ready!")
print("Download 'yolov6_disease_detection_results.zip' from the output section.")
print("\nBest model weights: results_package/weights/best_ckpt.pt")
print("\nHappy detecting! 🍅🌿")


