# Complete Data Pipeline Integration Guide

## 🎯 End-to-End Workflow

This guide integrates all data preparation steps from acquisition through training.

---

## 📊 Full Pipeline Overview

```
ACQUISITION          UNIFICATION              CONFIGURATION           TRAINING
    ↓                    ↓                         ↓                      ↓
Download Datasets → Merge & Standardize → Generate data.yaml → Train YOLOv8
(3 datasets)      (20 unified classes)   (YOLO format)        (Model ready)
```

---

## Step 1: Dataset Acquisition

**Reference**: `DATASET_ACQUISITION.md`

### 1.1 Download All Datasets

```bash
# Create raw data directory
mkdir -p data/raw

cd data/raw

# BNVD (17,000 images)
kaggle datasets download -d bipin-saha/bnvd
unzip bnvd.zip -d bnvd/

# TFP-BD (5,000 images) - Manual download from Mendeley
# 1. Visit: https://data.mendeley.com/
# 2. Search for "Traffic Fine Prediction Bangladesh"
# 3. Download and extract to data/raw/tfp-bd/

# Poribohon-BD (9,000 images) - Roboflow download
# Option A: Download via web UI
# Option B: Download via Roboflow API
# python scripts/download_roboflow.py

# Verify downloads
ls -la bnvd/
ls -la tfp-bd/
ls -la poribohon-bd/
```

### 1.2 Verify Dataset Structure

Each dataset should have this structure after extraction:

**BNVD:**
```
data/raw/bnvd/
├── images/
│   ├── *.jpg (17,000 images)
└── labels/
    └── *.txt (YOLO format)
```

**TFP-BD:**
```
data/raw/tfp-bd/
├── images/
│   ├── *.jpg (5,000 images)
└── annotations.json (COCO format)
```

**Poribohon-BD:**
```
data/raw/poribohon-bd/
├── images/
│   ├── *.jpg (9,000 images)
└── labels/
    └── *.txt (YOLO format)
```

---

## Step 2: Data Unification & Standardization

**Reference**: `DATA_UNIFICATION_GUIDE.md`

### 2.1 Class Mapping Overview

```
BNVD (17 classes) → UNIFIED (20 classes) ← TFP-BD (8 classes)
                           ↑
                    Poribohon-BD (12 classes)

Result: 20 unified classes covering violations + vehicle types
```

### 2.2 Run Unification Pipeline

```bash
# Navigate to project
cd c:\Users\mshif\OneDrive\Desktop\Intelligent\ Multi-Violation\ Traffic\ Enforcement\ System

# Activate environment
conda activate imv-tes

# Run unification script
python scripts/unify_datasets.py

# Expected output:
# ✓ BNVD: 17000 images processed
# ✓ TFP-BD: 5000 images processed
# ✓ Poribohon-BD: 9000 images processed
# ✓ Removed XX duplicate images
# ✓ Created train/val/test splits (70/15/15)
# ✓ Generated unification_report.json
```

### 2.3 Verify Unification Output

```bash
# Check created directories
ls -la data/unified/
# Output:
# drwxr-xr-x  train/
# drwxr-xr-x  val/
# drwxr-xr-x  test/
# -rw-r--r--  unification_report.json

# Check train split
ls data/unified/train/images/ | wc -l  # Should be ~17,500 images
ls data/unified/train/labels/ | wc -l  # Should be ~17,500 labels

# Validate labels
python scripts/validate_unified_dataset.py
```

### 2.4 Review Unification Report

```bash
# Print statistics
type data/unified/unification_report.json

# Expected output:
{
  "total_images": 31000,
  "datasets": {
    "bnvd": 17000,
    "tfp_bd": 5000,
    "poribohon": 9000
  },
  "splits": {
    "train": 21700,
    "val": 4650,
    "test": 4650
  },
  "class_distribution": {
    "0": 2100,   # Helmet violations
    "1": 1500,   # Triple riding
    ...
    "19": 800    # Human detection
  },
  "duplicates_removed": 45
}
```

---

## Step 3: Configuration File Generation

**Reference**: `DATA_YAML_GUIDE.md`

### 3.1 Generate data.yaml

```bash
# Run YAML generator
python scripts/generate_data_yaml.py

# Expected output:
# ✓ Dataset structure verified
# ✓ Statistics collected
# ✓ Labels validated
# ✓ Created data/unified/data.yaml
# ✓ Created data/unified/metadata.json
```

### 3.2 Verify data.yaml

```bash
# Validate configuration
python scripts/validate_data_yaml.py

# Expected output:
# ✓ File loaded successfully
# ✓ All required fields present
# ✓ All paths valid
# ✓ 20 classes defined
# ✓ Ready for training!
```

### 3.3 Inspect Generated Files

```bash
# View data.yaml
type data/unified/data.yaml

# Expected:
# path: data/unified
# train: train/images
# val: val/images
# test: test/images
# nc: 20
# names:
#   0: Helmet_violation
#   1: Triple_riding
#   ...
#   19: Human_detection

# View metadata.json (informational)
type data/unified/metadata.json
```

---

## Step 4: Pre-Training Verification

### 4.1 Complete Verification Script

Create `scripts/pre_training_check.py`:

```python
#!/usr/bin/env python3
"""
Complete pre-training verification
"""

import yaml
import json
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def run_pre_training_check():
    """Run all pre-training checks"""
    
    logger.info("\n" + "=" * 70)
    logger.info("🔍 PRE-TRAINING VERIFICATION")
    logger.info("=" * 70)
    
    project_root = Path("c:/Users/mshif/OneDrive/Desktop/Intelligent Multi-Violation Traffic Enforcement System")
    data_yaml = project_root / "data/unified/data.yaml"
    
    checks_passed = 0
    checks_total = 0
    
    # Check 1: data.yaml exists
    logger.info("\n[1] Checking data.yaml...")
    checks_total += 1
    
    if not data_yaml.exists():
        logger.error("  ❌ data.yaml not found")
    else:
        logger.info(f"  ✓ Found: {data_yaml}")
        checks_passed += 1
    
    # Check 2: Load and validate YAML
    logger.info("\n[2] Validating YAML structure...")
    checks_total += 1
    
    try:
        with open(data_yaml, 'r') as f:
            config = yaml.safe_load(f)
        
        # Verify required fields
        required = ['path', 'train', 'val', 'test', 'nc', 'names']
        missing = [f for f in required if f not in config]
        
        if missing:
            logger.error(f"  ❌ Missing fields: {missing}")
        else:
            logger.info(f"  ✓ All required fields present")
            checks_passed += 1
    
    except Exception as e:
        logger.error(f"  ❌ YAML error: {str(e)}")
    
    # Check 3: Verify paths
    logger.info("\n[3] Verifying data paths...")
    checks_total += 1
    
    try:
        data_root = project_root / config['path']
        paths_valid = True
        
        for split in ['train', 'val', 'test']:
            split_path = data_root / config[split]
            if not split_path.exists():
                logger.error(f"  ❌ {split} path not found: {split_path}")
                paths_valid = False
            else:
                img_count = len(list(split_path.glob('*.jpg')))
                logger.info(f"  ✓ {split}: {img_count} images")
        
        if paths_valid:
            checks_passed += 1
    
    except Exception as e:
        logger.error(f"  ❌ Path verification error: {str(e)}")
    
    # Check 4: Verify label files
    logger.info("\n[4] Verifying label files...")
    checks_total += 1
    
    try:
        labels_valid = True
        total_labels = 0
        
        for split in ['train', 'val', 'test']:
            labels_dir = data_root / split / 'labels'
            label_count = len(list(labels_dir.glob('*.txt')))
            total_labels += label_count
            
            if label_count == 0:
                logger.error(f"  ❌ {split}: No label files found")
                labels_valid = False
        
        if labels_valid and total_labels > 0:
            logger.info(f"  ✓ Total annotations: {total_labels}")
            checks_passed += 1
    
    except Exception as e:
        logger.error(f"  ❌ Label verification error: {str(e)}")
    
    # Check 5: Verify class configuration
    logger.info("\n[5] Verifying class configuration...")
    checks_total += 1
    
    try:
        nc = config['nc']
        names = config['names']
        
        if len(names) != nc:
            logger.error(f"  ❌ Class count mismatch: nc={nc}, names={len(names)}")
        else:
            logger.info(f"  ✓ {nc} classes configured")
            for cid, cname in list(names.items())[:5]:
                logger.info(f"    {cid}: {cname}")
            if len(names) > 5:
                logger.info(f"    ... and {len(names) - 5} more")
            checks_passed += 1
    
    except Exception as e:
        logger.error(f"  ❌ Class configuration error: {str(e)}")
    
    # Check 6: Python environment
    logger.info("\n[6] Verifying Python environment...")
    checks_total += 1
    
    try:
        import torch
        from ultralytics import YOLO
        import yaml
        
        logger.info(f"  ✓ PyTorch: {torch.__version__}")
        logger.info(f"  ✓ YOLO: {YOLO('yolov8n.pt').model}")
        logger.info(f"  ✓ PyYAML: installed")
        checks_passed += 1
    
    except Exception as e:
        logger.error(f"  ❌ Environment error: {str(e)}")
    
    # Summary
    logger.info("\n" + "=" * 70)
    logger.info(f"RESULTS: {checks_passed}/{checks_total} checks passed")
    logger.info("=" * 70)
    
    if checks_passed == checks_total:
        logger.info("\n✅ ALL CHECKS PASSED - READY TO TRAIN!")
        logger.info("\nNext command:")
        logger.info(f"  yolo detect train data={data_yaml} model=yolov8m.pt epochs=100")
        return True
    else:
        logger.error(f"\n❌ {checks_total - checks_passed} checks failed")
        logger.error("Please fix issues before training")
        return False


if __name__ == "__main__":
    import sys
    success = run_pre_training_check()
    sys.exit(0 if success else 1)
```

### 4.2 Run Pre-Training Check

```bash
python scripts/pre_training_check.py

# Expected output:
# ✓ data.yaml found
# ✓ All required fields present
# ✓ All paths verified
# ✓ Label files present
# ✓ Classes configured
# ✓ Environment ready
# 
# 6/6 checks passed - READY TO TRAIN!
```

---

## Step 5: Model Training

**Reference**: `TRAINING_GUIDE.md`

### 5.1 Train with CLI

```bash
# Basic training
yolo detect train data=data/unified/data.yaml model=yolov8m.pt epochs=100 imgsz=640 batch=16

# With custom settings
yolo detect train \
  data=data/unified/data.yaml \
  model=yolov8m.pt \
  epochs=200 \
  imgsz=640 \
  batch=16 \
  device=0 \
  patience=20 \
  save=True
```

### 5.2 Train with Python

```bash
# Run training script
python train_model.py --epochs 100 --batch 16

# Or with custom options
python train_model.py --epochs 150 --batch 8 --device 0
```

### 5.3 Monitor Training

```bash
# In separate terminal: TensorBoard
tensorboard --logdir runs/detect/imv-tes-training

# Visit: http://localhost:6006
```

---

## Step 6: Post-Training Validation

**Reference**: `EVALUATION_GUIDE.md`

### 6.1 Evaluate Model

```bash
# Run evaluation
python scripts/evaluate_model.py

# Expected output shows:
# • Validation metrics (mAP@0.5, mAP@0.5:0.95, Precision, Recall)
# • Test set statistics
# • Detection distribution by class
# • Plots saved to runs/evaluation/
```

### 6.2 Test on Sample Images

```bash
# Use inference script
python scripts/inference_visualization.py

# Or YOLOv8 CLI
yolo detect predict model=runs/detect/imv-tes-training/weights/best.pt source=data/unified/test/images
```

---

## 📋 Complete Workflow Checklist

### Phase 1: Acquisition
- [ ] ✓ BNVD dataset downloaded (17K images)
- [ ] ✓ TFP-BD dataset downloaded (5K images)
- [ ] ✓ Poribohon-BD dataset downloaded (9K images)
- [ ] ✓ All datasets extracted to data/raw/

### Phase 2: Unification
- [ ] ✓ Ran `python scripts/unify_datasets.py`
- [ ] ✓ Unified dataset created in data/unified/
- [ ] ✓ Train/Val/Test splits created (70/15/15)
- [ ] ✓ Ran `python scripts/validate_unified_dataset.py` ✓ PASSED

### Phase 3: Configuration
- [ ] ✓ Ran `python scripts/generate_data_yaml.py`
- [ ] ✓ data.yaml created with 20 classes
- [ ] ✓ metadata.json created
- [ ] ✓ Ran `python scripts/validate_data_yaml.py` ✓ PASSED

### Phase 4: Pre-Training
- [ ] ✓ Ran `python scripts/pre_training_check.py` ✓ ALL CHECKS PASSED
- [ ] ✓ Environment verified (PyTorch, YOLO, YAML)
- [ ] ✓ Paths validated
- [ ] ✓ Labels verified

### Phase 5: Training
- [ ] ✓ Training started: `yolo detect train data=data/unified/data.yaml ...`
- [ ] ✓ Monitoring in TensorBoard
- [ ] ✓ Training completed without errors

### Phase 6: Evaluation
- [ ] ✓ Ran `python scripts/evaluate_model.py`
- [ ] ✓ Performance metrics reviewed
- [ ] ✓ Model saved to runs/detect/imv-tes-training/weights/best.pt

### Phase 7: Deployment (Optional)
- [ ] ✓ API server running: `python api/main.py`
- [ ] ✓ Dashboard running: `streamlit run ui_dashboard.py`
- [ ] ✓ Ready for production

---

## 🚨 Troubleshooting

### Issue: "data.yaml not found"

```bash
# Verify file exists
ls -la data/unified/data.yaml

# If missing, regenerate
python scripts/generate_data_yaml.py
```

### Issue: "Missing 'train' split"

```bash
# Verify training directory structure
ls -la data/unified/train/
# Should have: images/ and labels/ subdirectories

# Regenerate from unified dataset
python scripts/unify_datasets.py
```

### Issue: "Class count mismatch"

```bash
# Check data.yaml
grep "nc:" data/unified/data.yaml  # Should be 20
grep "names:" data/unified/data.yaml | wc -l  # Should have 20 entries

# Regenerate if needed
python scripts/generate_data_yaml.py
```

### Issue: "Coordinate out of range"

```bash
# Validate labels
python scripts/validate_unified_dataset.py

# If issues found, run unification again with stricter validation
python scripts/unify_datasets.py
```

---

## 📊 Expected Results After Pipeline

### Data Statistics
- **Total images**: ~31,000
- **Training set**: ~21,700 (70%)
- **Validation set**: ~4,650 (15%)
- **Test set**: ~4,650 (15%)
- **Unified classes**: 20
- **Duplicates removed**: 30-50

### Training Metrics (Typical)
- **mAP@0.5**: 0.65-0.72
- **mAP@0.5:0.95**: 0.45-0.55
- **Precision**: 0.70-0.78
- **Recall**: 0.62-0.70

### File Structure After Pipeline

```
project_root/
├── data/
│   ├── raw/
│   │   ├── bnvd/
│   │   ├── tfp-bd/
│   │   └── poribohon-bd/
│   └── unified/
│       ├── train/
│       │   ├── images/ (21,700 images)
│       │   └── labels/ (21,700 labels)
│       ├── val/
│       ├── test/
│       ├── data.yaml ✓
│       ├── metadata.json ✓
│       └── unification_report.json ✓
├── runs/
│   └── detect/
│       └── imv-tes-training/ ✓
└── scripts/
    ├── unify_datasets.py
    ├── generate_data_yaml.py
    ├── validate_unified_dataset.py
    ├── validate_data_yaml.py
    └── pre_training_check.py
```

---

## 📖 Quick Reference

| Task | Command |
|------|---------|
| Unify datasets | `python scripts/unify_datasets.py` |
| Generate YAML | `python scripts/generate_data_yaml.py` |
| Validate YAML | `python scripts/validate_data_yaml.py` |
| Pre-training check | `python scripts/pre_training_check.py` |
| Train model | `yolo detect train data=data/unified/data.yaml ...` |
| Evaluate | `python scripts/evaluate_model.py` |
| Predict | `yolo detect predict model=runs/detect/imv-tes-training/weights/best.pt ...` |

