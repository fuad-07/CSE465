# 🚀 Quick Start Training Guide

## 🎯 Status: READY TO TRAIN ✅

Your unified dataset is prepared and verified. Start training immediately!

---

## Option 1: Quick Start (Recommended for First Run)

```bash
cd "c:\Users\mshif\OneDrive\Desktop\Intelligent Multi-Violation Traffic Enforcement System"

# Activate environment
conda activate imv-tes

# Start training with default settings
yolo detect train data=data/unified/data.yaml model=yolov8m.pt epochs=100 imgsz=640 batch=16
```

**Expected Results**:
- Training time: 4-8 hours (CPU), 1-2 hours (GPU)
- Best model saved to: `runs/detect/train/weights/best.pt`
- Results: `runs/detect/train/results.csv`

---

## Option 2: Custom Training (Advanced)

### High-Performance Settings (GPU)
```bash
yolo detect train \
  data=data/unified/data.yaml \
  model=yolov8l.pt \
  epochs=200 \
  imgsz=640 \
  batch=32 \
  device=0 \
  patience=20 \
  save=True \
  augment=True \
  flipud=0.5 \
  fliplr=0.5 \
  mosaic=1.0
```

### Lightweight Settings (CPU)
```bash
yolo detect train \
  data=data/unified/data.yaml \
  model=yolov8n.pt \
  epochs=50 \
  imgsz=416 \
  batch=8 \
  device=cpu \
  patience=10 \
  save=True
```

### Balanced Settings (GPU)
```bash
yolo detect train \
  data=data/unified/data.yaml \
  model=yolov8m.pt \
  epochs=150 \
  imgsz=640 \
  batch=16 \
  device=0 \
  patience=15 \
  save=True \
  val=True
```

---

## 📊 Dataset Summary

```
📦 Unified Dataset (data/unified/)
├── train/     12,116 images (70%)
├── val/        2,596 images (15%)
└── test/       2,597 images (15%)

📈 20 Classes:
   0: Helmet_violation
   1: Triple_riding
   2: Unauthorized_plate
   3: Broken_headlight
   4: Broken_taillight
   5: No_side_mirror
   6: Tinted_glass
   7: Modified_silencer
   8: Two_wheeler_wrong_lane
   9: Parking_violation
   10: Wrong_turn_signal
   11: Auto_rickshaw
   12: Truck
   13: Bus
   14: Car
   15: Motorcycle
   16: CNG
   17: Bicycle
   18: Rickshaw
   19: Human_detection

📊 Total Annotations: 81,514
```

---

## 🔧 Training Parameters Explained

| Parameter | Default | Notes |
|-----------|---------|-------|
| `data` | - | Path to data.yaml |
| `model` | yolov8m.pt | Model size: n(nano), s(small), m(medium), l(large), x(xlarge) |
| `epochs` | 100 | Number of training epochs |
| `imgsz` | 640 | Input image size |
| `batch` | 16 | Batch size (reduce if out of memory) |
| `device` | 0 | GPU device ID (cpu for CPU training) |
| `patience` | 20 | Early stopping patience (disable with -1) |
| `augment` | True | Enable data augmentation |
| `flipud` | 0.5 | Vertical flip probability |
| `fliplr` | 0.5 | Horizontal flip probability |

---

## 📈 Monitoring Training

### Option 1: Real-time Monitoring with TensorBoard
```bash
# In another terminal:
tensorboard --logdir runs/detect

# Visit: http://localhost:6006
```

### Option 2: Check Results CSV
```bash
# View training metrics
type runs/detect/train/results.csv
```

### Option 3: Command Line Output
Training progress will be displayed in console with:
- Loss metrics
- Class-wise accuracy
- Epoch progress

---

## ⚡ Performance Tips

### For Faster Training
- Use smaller model: `yolov8s.pt` or `yolov8n.pt`
- Reduce image size: `imgsz=416`
- Use GPU if available: `device=0`
- Increase batch size (if memory allows): `batch=32`

### For Better Accuracy
- Use larger model: `yolov8l.pt` or `yolov8x.pt`
- More epochs: `epochs=200`
- Higher image size: `imgsz=960`
- Enable augmentation: `augment=True`
- Smaller batch size for stability: `batch=8`

### For CPU Training
```bash
yolo detect train \
  data=data/unified/data.yaml \
  model=yolov8n.pt \
  epochs=50 \
  batch=8 \
  device=cpu \
  patience=10
```

---

## 🛑 Stopping Training

**To pause/stop**:
- Press `Ctrl+C` in the terminal
- Last checkpoint will be saved

**Resume training**:
```bash
yolo detect train data=data/unified/data.yaml model=runs/detect/train/weights/last.pt epochs=100 resume=True
```

---

## 📁 Output Structure

After training completes:

```
runs/detect/train/
├── weights/
│   ├── best.pt        ⭐ Best model (highest validation mAP)
│   └── last.pt        Last checkpoint
├── results.csv        Detailed metrics
├── results.png        Performance plots
├── confusion_matrix.png
├── val_batch*.jpg     Validation visualization
└── events.out.tfevents  TensorBoard logs
```

---

## ✅ Verification Before Training

Run this to confirm everything is ready:

```bash
python scripts/pre_training_check.py
```

You should see:
```
7/7 checks passed
✅ ALL CHECKS PASSED - READY TO TRAIN!
```

---

## 🚨 Troubleshooting

### "CUDA out of memory"
```bash
# Reduce batch size
yolo detect train data=data/unified/data.yaml model=yolov8m.pt batch=8
```

### "Module not found"
```bash
# Reinstall required packages
conda activate imv-tes
pip install ultralytics torch torchvision pyyaml
```

### "data.yaml not found"
```bash
# Make sure you're in the correct directory
cd "c:\Users\mshif\OneDrive\Desktop\Intelligent Multi-Violation Traffic Enforcement System"

# Verify file exists
dir data\unified\data.yaml
```

### Training too slow
- Use smaller model: `model=yolov8n.pt`
- Use GPU: `device=0`
- Reduce image size: `imgsz=416`

---

## 📊 Expected Results

After 100 epochs on 17,309 images:

**Typical Metrics**:
- **mAP@0.5**: 0.60-0.70
- **mAP@0.5:0.95**: 0.40-0.50
- **Precision**: 0.68-0.76
- **Recall**: 0.60-0.68

**Training Duration**:
- CPU: 4-8 hours
- GPU (NVIDIA): 1-2 hours
- GPU (weak): 2-4 hours

---

## 🎉 Next Steps After Training

1. **Evaluate on Test Set**
   ```bash
   yolo detect val model=runs/detect/train/weights/best.pt
   ```

2. **Make Predictions**
   ```bash
   yolo detect predict model=runs/detect/train/weights/best.pt source=image.jpg
   ```

3. **Export Model**
   ```bash
   yolo export model=runs/detect/train/weights/best.pt format=onnx
   ```

4. **Deploy**
   - Use FastAPI: `python api/main.py`
   - Use Streamlit: `streamlit run ui_dashboard.py`

---

## 📞 Quick Reference

| Task | Command |
|------|---------|
| Train | `yolo detect train data=data/unified/data.yaml model=yolov8m.pt epochs=100` |
| Validate | `yolo detect val model=runs/detect/train/weights/best.pt` |
| Predict | `yolo detect predict model=runs/detect/train/weights/best.pt source=image.jpg` |
| Export | `yolo export model=runs/detect/train/weights/best.pt format=onnx` |
| Check | `python scripts/pre_training_check.py` |

---

## 🎯 Ready to Start?

**Run this command now:**

```bash
conda activate imv-tes ; yolo detect train data=data/unified/data.yaml model=yolov8m.pt epochs=100 imgsz=640 batch=16
```

**✅ Training will begin immediately!**

---

**Good luck! 🚀**
