#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
Test script for Enhanced YOLOv6 Disease Detection Model
This script validates that the enhanced architecture can be instantiated correctly.
"""

import torch
import sys
import os

# Add project root to path
ROOT = os.getcwd()
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from yolov6.utils.config import Config
from yolov6.models.yolo import build_model


def test_model_instantiation(config_path, device='cpu'):
    """
    Test if the enhanced model can be instantiated properly.
    
    Args:
        config_path (str): Path to configuration file
        device (str): Device to use ('cpu' or 'cuda')
    
    Returns:
        bool: True if test passes, False otherwise
    """
    print(f"\n{'='*70}")
    print(f"Testing Enhanced YOLOv6 Model Instantiation")
    print(f"Config: {config_path}")
    print(f"{'='*70}\n")
    
    try:
        # Load configuration
        print("1. Loading configuration...")
        cfg = Config.fromfile(config_path)
        if not hasattr(cfg, 'training_mode'):
            setattr(cfg, 'training_mode', 'repvgg')
        print("   ✓ Configuration loaded successfully")
        
        # Create model
        print("\n2. Building model...")
        num_classes = 10  # Default for disease detection
        model = build_model(cfg, num_classes, device)
        print("   ✓ Model built successfully")
        
        # Print model architecture
        print("\n3. Model Architecture:")
        print(f"   - Backbone: {cfg.model.backbone.type}")
        print(f"   - Neck: {cfg.model.neck.type}")
        print(f"   - Head: {cfg.model.head.type}")
        print(f"   - P2 Fusion: {cfg.model.backbone.get('fuse_P2', False)}")
        if 'cbam_reduction' in cfg.model.backbone:
            print(f"   - CBAM Reduction: {cfg.model.backbone.cbam_reduction}")
        
        # Test forward pass
        print("\n4. Testing forward pass...")
        batch_size = 2
        img_size = 640
        dummy_input = torch.randn(batch_size, 3, img_size, img_size).to(device)
        
        model.eval()
        with torch.no_grad():
            output = model(dummy_input)
        
        if isinstance(output, (list, tuple)):
            print(f"   ✓ Forward pass successful")
            print(f"   - Output type: {type(output)}")
            if len(output) > 0:
                print(f"   - Number of outputs: {len(output)}")
                if isinstance(output[0], torch.Tensor):
                    print(f"   - First output shape: {output[0].shape}")
        else:
            print(f"   ✓ Forward pass successful")
            print(f"   - Output shape: {output.shape}")
        
        # Count parameters
        print("\n5. Model Statistics:")
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"   - Total parameters: {total_params:,}")
        print(f"   - Trainable parameters: {trainable_params:,}")
        print(f"   - Model size: {total_params * 4 / (1024**2):.2f} MB (FP32)")
        
        # Check for CBAM modules
        print("\n6. Checking CBAM Integration:")
        cbam_count = sum(1 for name, _ in model.named_modules() if 'cbam' in name.lower())
        if cbam_count > 0:
            print(f"   ✓ Found {cbam_count} CBAM modules")
        else:
            print(f"   ⚠ No CBAM modules found (may not be using CBAM-enhanced backbone)")
        
        print(f"\n{'='*70}")
        print("✓ All tests passed successfully!")
        print(f"{'='*70}\n")
        return True
        
    except Exception as e:
        print(f"\n{'='*70}")
        print(f"✗ Test failed with error:")
        print(f"  {type(e).__name__}: {str(e)}")
        print(f"{'='*70}\n")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main test function"""
    print("\n" + "="*70)
    print("Enhanced YOLOv6 Model Validation Suite")
    print("="*70)
    
    # Test configurations
    configs_to_test = [
        'configs/yolov6s_disease_detection.py',
        'configs/yolov6s_disease_detection_finetune.py'
    ]
    
    results = {}
    for config in configs_to_test:
        if os.path.exists(config):
            results[config] = test_model_instantiation(config, device='cpu')
        else:
            print(f"\n⚠ Warning: Config file not found: {config}")
            results[config] = False
    
    # Summary
    print("\n" + "="*70)
    print("Test Summary:")
    print("="*70)
    for config, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {status}: {config}")
    print("="*70 + "\n")
    
    # Return exit code
    all_passed = all(results.values())
    return 0 if all_passed else 1


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)

