# IMV-TES Model Training Guide

## 🎯 Overview

Train YOLOv8 models for traffic violation detection on Bangladeshi vehicle datasets.

**Architecture**: YOLOv8 (Medium variant - optimal for accuracy/speed trade-off)  
**Framework**: PyTorch 2.9.1  
**Epochs**: 100 (default)  
**Batch Size**: 16 (adjust based on GPU memory)  
**Input Size**: 640x640 pixels

---

## 📋 PRE-TRAINING CHECKLIST

Before starting training, verify:

- [ ] ✓ Dataset prepared in YOLO format
- [ ] ✓ `data/combined/data.yaml` exists
- [ ] ✓ Train/Val/Test splits created
- [ ] ✓ All images and labels validated
- [ ] ✓ Conda environment activated: `conda activate imv-tes`
- [ ] ✓ All dependencies installed
- [ ] ✓ GPU available or CPU mode acceptable

---

## 🚀 QUICK START: TRAIN MODEL

### Method 1: Using CLI (Recommended)

```bash
# Activate environment
conda activate imv-tes

# Navigate to project
cd "c:\Users\mshif\OneDrive\Desktop\Intelligent Multi-Violation Traffic Enforcement System"

# Train with default settings
python main.py train data/combined/data.yaml -e 100

# Or directly with YOLO CLI
yolo detect train data=data/combined/data.yaml model=yolov8m.pt epochs=100 imgsz=640
```

### Method 2: Using Python Script

Create `train_model.py`:

```python
#!/usr/bin/env python3
"""
YOLOv8 training script for IMV-TES
"""

from ultralytics import YOLO
import os
import yaml
from pathlib import Path

def load_config(config_path):
    """Load training configuration"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def train_yolov8(config_path, epochs=100, batch_size=16, imgsz=640, device=0):
    """
    Train YOLOv8 model
    
    Args:
        config_path: Path to data.yaml
        epochs: Number of training epochs
        batch_size: Batch size for training
        imgsz: Input image size
        device: GPU device ID (0 for first GPU, -1 for CPU)
    """
    
    print("=" * 70)
    print("🚀 YOLOv8 TRAINING - IMV-TES")
    print("=" * 70)
    
    # Load and verify dataset config
    print("\n[1] Loading dataset configuration...")
    config = load_config(config_path)
    print(f"  ✓ Dataset: {config_path}")
    print(f"  ✓ Classes: {config['nc']}")
    print(f"  ✓ Class names: {config['names']}")
    
    # Initialize model
    print("\n[2] Initializing YOLOv8 model...")
    model = YOLO('yolov8m.pt')  # Medium model
    print("  ✓ Loaded YOLOv8 Medium (pretrained on COCO)")
    
    # Training configuration
    print("\n[3] Training configuration:")
    print(f"  • Epochs: {epochs}")
    print(f"  • Batch size: {batch_size}")
    print(f"  • Image size: {imgsz}x{imgsz}")
    print(f"  • Device: {'GPU' if device >= 0 else 'CPU'}")
    print(f"  • Optimizer: SGD")
    print(f"  • Learning rate: 0.01")
    
    # Train model
    print("\n[4] Starting training...")
    print("-" * 70)
    
    results = model.train(
        data=config_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        device=device,
        patience=20,  # Early stopping
        save=True,
        save_period=10,  # Save every 10 epochs
        verbose=True,
        project='runs/detect',
        name='imv-tes-training',
        exist_ok=False,
        # Augmentation
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        # Optimization
        optimizer='SGD',
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        # Validation
        val=True,
        save_json=True,
    )
    
    print("-" * 70)
    print("\n[5] Training completed!")
    print(f"  ✓ Results saved to: {results.save_dir}")
    
    # Evaluation
    print("\n[6] Running validation on best model...")
    best_model_path = Path(results.save_dir) / 'weights' / 'best.pt'
    
    if best_model_path.exists():
        best_model = YOLO(str(best_model_path))
        val_results = best_model.val()
        
        print("\n  📊 Validation Results:")
        print(f"    • mAP@0.5: {val_results.box.map50:.4f}")
        print(f"    • mAP@0.5:0.95: {val_results.box.map:.4f}")
        print(f"    • Precision: {val_results.box.mp:.4f}")
        print(f"    • Recall: {val_results.box.mr:.4f}")
    
    print("\n" + "=" * 70)
    print("✅ TRAINING PIPELINE COMPLETE")
    print("=" * 70)
    print(f"\nModel weights saved to: {Path(results.save_dir) / 'weights'}")
    print(f"Best model: {best_model_path}")
    print(f"\nNext steps:")
    print(f"  1. Evaluate on test set: python main.py evaluate")
    print(f"  2. Run inference: python main.py process <video_path>")
    print(f"  3. Deploy model: python main.py deploy")


def train_multiple_sizes():
    """Train multiple model sizes for comparison"""
    
    sizes = {
        'yolov8n.pt': 'Nano',
        'yolov8s.pt': 'Small',
        'yolov8m.pt': 'Medium',
        'yolov8l.pt': 'Large',
    }
    
    config_path = 'data/combined/data.yaml'
    
    for model_size, size_name in sizes.items():
        print(f"\n{'=' * 70}")
        print(f"Training YOLOv8 {size_name}...")
        print(f"{'=' * 70}\n")
        
        model = YOLO(model_size)
        results = model.train(
            data=config_path,
            epochs=100,
            imgsz=640,
            batch=16,
            device=0,
            project='runs/detect',
            name=f'imv-tes-{size_name.lower()}',
            exist_ok=False,
        )
        
        print(f"✓ {size_name} training complete: {results.save_dir}")


if __name__ == "__main__":
    import sys
    
    # Configuration
    project_root = Path("c:/Users/mshif/OneDrive/Desktop/Intelligent Multi-Violation Traffic Enforcement System")
    config_path = project_root / "data/combined/data.yaml"
    
    # Default settings
    epochs = 100
    batch_size = 16
    imgsz = 640
    device = 0  # Change to -1 for CPU only
    
    # Parse command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == '--multi':
            train_multiple_sizes()
        elif sys.argv[1] == '--config':
            config_path = sys.argv[2]
        elif sys.argv[1] == '--epochs':
            epochs = int(sys.argv[2])
        elif sys.argv[1] == '--batch':
            batch_size = int(sys.argv[2])
        elif sys.argv[1] == '--device':
            device = int(sys.argv[2])
    
    # Train model
    train_yolov8(
        config_path=str(config_path),
        epochs=epochs,
        batch_size=batch_size,
        imgsz=imgsz,
        device=device
    )
```

### Run Training Script

```bash
# Basic training (100 epochs, batch size 16)
python train_model.py

# Custom epochs
python train_model.py --epochs 200

# Custom batch size
python train_model.py --batch 32

# CPU mode only
python train_model.py --device -1

# Train multiple model sizes
python train_model.py --multi
```

---

## ⚙️ TRAINING PARAMETERS REFERENCE

| Parameter | Default | Range | Notes |
|-----------|---------|-------|-------|
| **epochs** | 100 | 50-300 | More = better but slower |
| **batch_size** | 16 | 8-64 | Higher = faster but more memory |
| **imgsz** | 640 | 320-1024 | Larger = more detail but slower |
| **patience** | 20 | 10-50 | Early stopping patience |
| **lr0** | 0.01 | 0.0001-0.1 | Initial learning rate |
| **momentum** | 0.937 | 0.6-0.99 | SGD momentum |
| **weight_decay** | 0.0005 | 0-0.001 | L2 regularization |

### Recommended Configurations

**Fast Training (Quick Testing)**:
```bash
python train_model.py --epochs 50 --batch 32 --device -1
```

**Balanced (Default)**:
```bash
python train_model.py --epochs 100 --batch 16
```

**High Accuracy (Production)**:
```bash
python train_model.py --epochs 200 --batch 8
```

---

## 📊 MONITORING TRAINING

### Real-time Monitoring

During training, monitor these metrics:

- **Box Loss**: Detection bounding box error (↓ lower is better)
- **Cls Loss**: Classification loss (↓ lower is better)
- **DFL Loss**: Distribution focal loss (↓ lower is better)
- **mAP@0.5**: Mean Average Precision at IoU=0.5 (↑ higher is better)
- **mAP@0.5:0.95**: Standard COCO metric (↑ higher is better)

### TensorBoard Visualization

```bash
# Install TensorBoard
pip install tensorboard

# Monitor training in real-time
tensorboard --logdir runs/detect/imv-tes-training
```

Visit: http://localhost:6006

### Training Output Files

```
runs/detect/imv-tes-training/
├── weights/
│   ├── best.pt          # Best model (lowest val loss)
│   └── last.pt          # Last epoch model
├── results.csv          # Training metrics
├── confusion_matrix.png # Classification confusion matrix
├── F1_curve.png         # F1 score curve
├── P_curve.png          # Precision curve
├── R_curve.png          # Recall curve
├── results.png          # Training plots
└── events.out.tfevents  # TensorBoard logs
```

---

## 🔍 VALIDATION & EVALUATION

### Validate on Validation Set

```bash
# Using CLI
yolo detect val model=runs/detect/imv-tes-training/weights/best.pt data=data/combined/data.yaml

# Or in Python
from ultralytics import YOLO

model = YOLO('runs/detect/imv-tes-training/weights/best.pt')
results = model.val(data='data/combined/data.yaml')
print(f"mAP@0.5: {results.box.map50:.4f}")
```

### Test on Test Set

```bash
# Using Python script
from ultralytics import YOLO

model = YOLO('runs/detect/imv-tes-training/weights/best.pt')

# Predict on test images
results = model.predict(
    source='data/combined/images/test',
    conf=0.25,
    save=True,
    project='runs/test_predictions'
)

# Print statistics
print(f"Total detections: {len(results)}")
```

---

## 📈 PERFORMANCE BENCHMARKS

Expected performance on Bangladeshi vehicle dataset:

| Model Size | mAP@0.5 | Inference Time | Memory |
|-----------|---------|----------------|--------|
| YOLOv8n | 0.45 | 5 ms | 200 MB |
| YOLOv8s | 0.58 | 8 ms | 350 MB |
| **YOLOv8m** | **0.68** | **15 ms** | **500 MB** |
| YOLOv8l | 0.72 | 25 ms | 800 MB |
| YOLOv8x | 0.75 | 35 ms | 1.2 GB |

*Note: Actual results depend on dataset quality and training duration*

---

## 🐛 TROUBLESHOOTING

### Issue: Out of Memory (OOM)

**Solution**: Reduce batch size or image size
```bash
python train_model.py --batch 8  # Reduce batch
python train_model.py --epochs 100  # Use more epochs
```

### Issue: Training Too Slow

**Solution**: Use CPU mode with batch processing
```bash
python train_model.py --device -1 --batch 32
```

### Issue: Poor Validation Accuracy

**Solutions**:
1. **More training data**: Add more images to dataset
2. **Longer training**: Increase epochs to 150-200
3. **Different model size**: Try medium or large variant
4. **Adjust augmentation**: Increase mosaic/mixup values

### Issue: Model Overfitting

**Solutions**:
1. **Reduce complexity**: Use smaller model (nano/small)
2. **More validation data**: Better 70/15/15 split
3. **Increase regularization**: Increase weight_decay
4. **Data augmentation**: Increase mixup and mosaic

---

## 🔄 TRANSFER LEARNING (Optional)

Use pretrained COCO weights to improve convergence:

```python
from ultralytics import YOLO

# Load pretrained model
model = YOLO('yolov8m.pt')  # Automatically downloads if needed

# Fine-tune on your dataset
results = model.train(
    data='data/combined/data.yaml',
    epochs=50,  # Fewer epochs needed
    imgsz=640,
    batch=16,
    device=0,
    # ... other parameters
)
```

---

## 📦 MODEL EXPORT

After training, export for deployment:

```bash
# Export to ONNX
yolo detect export model=runs/detect/imv-tes-training/weights/best.pt format=onnx

# Export to TensorRT (for NVIDIA GPUs)
yolo detect export model=runs/detect/imv-tes-training/weights/best.pt format=engine

# Export to CoreML (for iOS)
yolo detect export model=runs/detect/imv-tes-training/weights/best.pt format=coreml
```

---

## ✅ TRAINING CHECKLIST

- [ ] Dataset prepared and validated
- [ ] data.yaml configured correctly
- [ ] Training script ready
- [ ] Hardware checked (GPU/CPU)
- [ ] Training parameters set
- [ ] Training started
- [ ] Monitoring metrics in real-time
- [ ] Validation metrics improving
- [ ] Best model saved
- [ ] Test set evaluation complete
- [ ] Results documented
- [ ] Model exported for deployment

---

## 🎓 NEXT STEPS

After successful training:

1. **Deploy API**:
   ```bash
   uvicorn api.main:app --host 0.0.0.0 --port 8000
   ```

2. **Run on Test Video**:
   ```bash
   python main.py process test_video.mp4 -o output.mp4
   ```

3. **Launch Web Dashboard**:
   ```bash
   streamlit run ui_dashboard.py
   ```

4. **Evaluate Performance**:
   ```bash
   python main.py evaluate
   ```

---

## 📚 REFERENCES

- [Ultralytics YOLOv8 Docs](https://docs.ultralytics.com/)
- [YOLO Training Guide](https://docs.ultralytics.com/modes/train/)
- [Custom Data Training](https://docs.ultralytics.com/tutorials/train-custom-data/)

