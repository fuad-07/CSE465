#!/usr/bin/env python3
"""
Optimized GPU Training Script for RTX 4050 (6GB VRAM)
Solves CUDA out-of-memory issues with reduced batch size and memory optimization
"""

import torch
import os
from ultralytics import YOLO
from pathlib import Path
import sys

def configure_memory():
    """Configure PyTorch CUDA memory management for 6GB GPU"""
    # Enable memory fragmentation reduction
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    
    # Enable memory efficient attention (if available)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = False  # Better for different image sizes
        print("  ✅ Memory optimization enabled")

def main():
    print("=" * 70)
    print("🎯 OPTIMIZED GPU TRAINING - RTX 4050 (6GB VRAM)")
    print("=" * 70)
    
    # Configure memory
    print("\n⚙️  Configuring CUDA memory...")
    configure_memory()
    
    # Check GPU
    print("\n📊 GPU Information:")
    cuda_available = torch.cuda.is_available()
    print(f"  CUDA Available: {cuda_available}")
    if cuda_available:
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA Version: {torch.version.cuda}")
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"  GPU Memory: {gpu_memory:.1f} GB")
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
    
    # Training parameters optimized for 6GB GPU
    batch_size = 12  # Further reduced to prevent CPU memory issues
    imgsz = 640
    epochs = 75  # Reduced from 150 to shorten training time
    patience = 20
    
    # Start training with memory-optimized settings
    print("\n🚀 Starting training with memory optimization...")
    print("  Model: YOLOv8 Small")
    print(f"  Epochs: {epochs}")
    print(f"  Batch Size: {batch_size} (optimized for 6GB VRAM)")
    print(f"  Image Size: {imgsz}")
    print(f"  Device: {'GPU (RTX 4050)' if cuda_available else 'CPU'}")
    print(f"  Patience: {patience} (early stopping)")
    print("  Memory Optimization: Enabled (expandable_segments)")
    print("\n" + "=" * 70)
    
    device = 0 if cuda_available else 'cpu'
    
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,  # Reduced from 32 to 16
        device=device,
        patience=patience,
        augment=True,
        save=True,
        verbose=True,
        project='runs/detect',
        name='train',
        # Memory optimization settings
        half=True,  # Use FP16 (half precision) to reduce memory
        cache=False,  # Don't cache images in memory
        workers=1,  # Single worker to prevent CPU memory overflow
        optimizer='SGD',  # Lighter optimizer than Adam
        mosaic=0.5,  # Reduce mosaic augmentation probability
        copy_paste=0.0,  # Disable copy-paste augmentation to save memory
        close_mosaic=10,  # Disable mosaic augmentation in last 10 epochs to save memory
    )
    
    print("\n" + "=" * 70)
    print("✅ TRAINING COMPLETE!")
    print("=" * 70)
    print(f"\nResults saved to: runs/detect/train/")
    print(f"Best model: runs/detect/train/weights/best.pt")
    
    return results

if __name__ == "__main__":
    main()
