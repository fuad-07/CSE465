#!/usr/bin/env python3
"""
GPU Training Script for IMV-TES with RTX 4050
Starts YOLOv8 training on unified dataset
"""

import torch
from ultralytics import YOLO
from pathlib import Path
import os
import sys

def main():
    print("=" * 70)
    print("🎯 STARTING GPU TRAINING - RTX 4050 OPTIMIZED")
    print("=" * 70)
    
    # Check GPU
    print("\n📊 GPU Information:")
    cuda_available = torch.cuda.is_available()
    print(f"  CUDA Available: {cuda_available}")
    if cuda_available:
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA Version: {torch.version.cuda}")
    print(f"  PyTorch Version: {torch.__version__}")
    
    # Paths
    base_dir = Path(__file__).parent
    data_yaml = base_dir / "data" / "unified_dataset" / "data.yaml"
    
    # Verify dataset
    if not data_yaml.exists():
        print(f"\n❌ ERROR: {data_yaml} not found!")
        sys.exit(1)
    
    print(f"\n✅ Dataset config found: {data_yaml}")
    
    # Clean corrupted model
    model_file = base_dir / "yolov8s.pt"
    if model_file.exists():
        try:
            print("\n🧹 Cleaning corrupted model file...")
            model_file.unlink()
            print("  ✅ Cleaned")
        except:
            pass
    
    # Load model (will auto-download if missing)
    print("\n🤖 Loading YOLOv8 Small model...")
    model = YOLO('yolov8s.pt')
    
    # Start training
    print("\n🚀 Starting training...")
    print("  Model: YOLOv8 Small")
    print("  Epochs: 150")
    print("  Batch Size: 32")
    print("  Image Size: 640")
    device = 0 if cuda_available else 'cpu'
    print(f"  Device: {'GPU (RTX 4050)' if cuda_available else 'CPU'}")
    print("  Patience: 20 (early stopping)")
    print("\n" + "=" * 70)
    
    results = model.train(
        data=str(data_yaml),
        epochs=150,
        imgsz=640,
        batch=32,
        device=device,
        patience=20,
        augment=True,
        save=True,
        verbose=True,
        project='runs/detect',
        name='train'
    )
    
    print("\n" + "=" * 70)
    print("✅ TRAINING COMPLETE!")
    print("=" * 70)
    print(f"\nResults saved to: runs/detect/train/")
    print(f"Best model: runs/detect/train/weights/best.pt")
    
    return results

if __name__ == "__main__":
    main()
