#!/usr/bin/env python3
"""
GPU-Optimized Training Script for RTX 4050
Configures training to maximize GPU performance
"""

import subprocess
import sys
from pathlib import Path

def check_gpu():
    """Check GPU availability"""
    try:
        import torch
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
            cuda_version = torch.version.cuda
            print("\n" + "="*70)
            print("✅ GPU DETECTED")
            print("="*70)
            print(f"GPU Device: {device_name}")
            print(f"CUDA Version: {cuda_version}")
            print(f"PyTorch Version: {torch.__version__}")
            return True
        else:
            print("\n⚠️  GPU NOT DETECTED - FALLING BACK TO CPU")
            return False
    except Exception as e:
        print(f"Error checking GPU: {e}")
        return False

def train_with_gpu():
    """Train using GPU optimization"""
    print("\n" + "="*70)
    print("🚀 STARTING GPU-OPTIMIZED TRAINING")
    print("="*70)
    print("\nGPU Training Configuration:")
    print("  Model:       YOLOv8 Medium (yolov8m.pt)")
    print("  Device:      RTX 4050 (CUDA enabled)")
    print("  Epochs:      150 (for optimal accuracy)")
    print("  Batch Size:  32 (GPU optimized)")
    print("  Image Size:  640x640")
    print("  Augmentation: Enabled")
    print("\nExpected Training Time: 2-4 hours")
    print("="*70 + "\n")
    
    # GPU-optimized training command
    command = [
        "yolo", "detect", "train",
        "data=data/unified/data.yaml",
        "model=yolov8m.pt",
        "epochs=150",
        "imgsz=640",
        "batch=32",
        "device=0",
        "patience=20",
        "save=True",
        "augment=True",
        "flipud=0.5",
        "fliplr=0.5",
        "mosaic=1.0",
        "hsv_h=0.015",
        "hsv_s=0.7",
        "hsv_v=0.4",
        "degrees=10",
        "translate=0.1",
        "scale=0.5",
        "perspective=0.0",
        "warmup_epochs=3",
        "lr0=0.01",
        "lrf=0.01",
    ]
    
    try:
        subprocess.run(command, check=True)
        print("\n" + "="*70)
        print("✅ TRAINING COMPLETE")
        print("="*70)
        print(f"\nBest Model: runs/detect/train/weights/best.pt")
        print(f"Metrics: runs/detect/train/results.csv")
        print(f"Plots: runs/detect/train/results.png")
        print("="*70 + "\n")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Training failed: {e}")
        sys.exit(1)

def train_with_cpu():
    """Fallback CPU training"""
    print("\n" + "="*70)
    print("🚀 STARTING CPU TRAINING (FALLBACK)")
    print("="*70)
    print("\nCPU Training Configuration:")
    print("  Model:       YOLOv8 Nano (yolov8n.pt)")
    print("  Device:      CPU")
    print("  Epochs:      50")
    print("  Batch Size:  8")
    print("  Image Size:  416x416")
    print("\nExpected Training Time: 8-16 hours")
    print("="*70 + "\n")
    
    command = [
        "yolo", "detect", "train",
        "data=data/unified/data.yaml",
        "model=yolov8n.pt",
        "epochs=50",
        "imgsz=416",
        "batch=8",
        "device=cpu",
        "patience=10",
    ]
    
    try:
        subprocess.run(command, check=True)
        print("\n✅ CPU Training Complete")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Training failed: {e}")
        sys.exit(1)

if __name__ == '__main__':
    print("\n" + "█"*70)
    print("█" + " "*68 + "█")
    print("█" + "  🎯 GPU-OPTIMIZED TRAINING FOR RTX 4050  ".center(68) + "█")
    print("█" + " "*68 + "█")
    print("█"*70)
    
    # Check for GPU
    gpu_available = check_gpu()
    
    if gpu_available:
        train_with_gpu()
    else:
        print("\n⚠️  GPU not available. Using CPU fallback...")
        train_with_cpu()
