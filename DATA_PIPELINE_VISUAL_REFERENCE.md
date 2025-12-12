# Data Pipeline - Visual Reference & Architecture

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    IMV-TES DATA PREPROCESSING PIPELINE                  │
└─────────────────────────────────────────────────────────────────────────┘

PHASE 1: ACQUISITION
═══════════════════════════════════════════════════════════════════════════
    
    Kaggle              Mendeley               Roboflow
      ↓                   ↓                       ↓
  BNVD (17K)      TFP-BD (5K)          Poribohon-BD (9K)
  17 classes      8 classes              12 classes
  YOLO format    COCO format             YOLO format
  
    └──────────────────────┬──────────────────────┘
                           ↓
              data/raw/ (downloaded)


PHASE 2: UNIFICATION & STANDARDIZATION
═══════════════════════════════════════════════════════════════════════════

┌─────────────────┐  ┌──────────────────┐  ┌──────────────────┐
│  BNVD Dataset   │  │  TFP-BD Dataset  │  │ Poribohon Dataset│
│  17 classes     │  │  8 classes       │  │  12 classes      │
│  YOLO format    │  │  COCO format     │  │  YOLO format     │
└────────┬────────┘  └────────┬─────────┘  └────────┬─────────┘
         │                    │                    │
         │  Process           │  Convert           │  Process
         │  BNVD→Unified      │  COCO→YOLO         │  Porib→Unified
         │                    │                    │
         └────────┬───────────┴────────┬───────────┘
                  │                    │
                  ↓                    ↓
        ┌─────────────────┐  ┌─────────────────┐
        │  Map Classes    │  │  Normalize      │
        │  (BNVD→20)      │  │  Coordinates    │
        │  (TFP→20)       │  │  (0-1 range)    │
        │  (Porib→20)     │  │                 │
        └────────┬────────┘  └────────┬────────┘
                 │                    │
                 └────────┬───────────┘
                          ↓
                  ┌──────────────────────┐
                  │ Merged Dataset       │
                  │ (31,000 images)      │
                  │ (Unified classes)    │
                  └──────────┬───────────┘
                             ↓
                  ┌──────────────────────┐
                  │  Deduplicate Images  │
                  │  (Remove 30-50 dups) │
                  └──────────┬───────────┘
                             ↓
                  ┌──────────────────────┐
                  │ Create Splits        │
                  │ Train: 70%           │
                  │ Val:   15%           │
                  │ Test:  15%           │
                  └──────────┬───────────┘
                             ↓
                  data/unified/ (organized)


PHASE 3: CONFIGURATION
═══════════════════════════════════════════════════════════════════════════

    Unified Dataset
    (31,000 images)
         │
         │  Generate data.yaml
         │  • Verify structure
         │  • Collect statistics
         │  • Validate labels
         │  • Create config
         ↓
    ┌─────────────────────┐
    │   data.yaml         │  ← YOLOv8 configuration file
    ├─────────────────────┤
    │ path: data/unified  │
    │ train: train/images │
    │ val:   val/images   │
    │ test:  test/images  │
    │ nc: 20              │
    │ names: [...]        │
    └─────────────────────┘
         ↓
    ┌─────────────────────┐
    │  metadata.json      │  ← Reference information
    └─────────────────────┘
         ↓
    ┌─────────────────────┐
    │ unification_report  │  ← Statistics & logs
    └─────────────────────┘


PHASE 4: VALIDATION
═══════════════════════════════════════════════════════════════════════════

    7-Point Pre-Training Check
    
    ✓ Check 1: data.yaml exists
    ✓ Check 2: YAML structure valid
    ✓ Check 3: Data paths verified
    ✓ Check 4: Label files present
    ✓ Check 5: Classes configured
    ✓ Check 6: Environment ready
    ✓ Check 7: Metadata present
    
         All checks pass → READY TO TRAIN


PHASE 5: TRAINING & BEYOND
═══════════════════════════════════════════════════════════════════════════

    data.yaml
       ↓
    Train YOLOv8
       ↓
    Model Checkpoints
       ├── runs/detect/imv-tes-training/
       ├── weights/best.pt
       ├── weights/last.pt
       └── results.csv
       ↓
    Evaluate Model
       ↓
    Deploy System (API/Dashboard/Inference)
```

---

## 📂 Directory Structure

### Before Preprocessing

```
data/
├── raw/
│   ├── bnvd/
│   │   ├── images/ (17,000 JPGs)
│   │   └── labels/ (YOLO format .txt)
│   ├── tfp-bd/
│   │   ├── images/ (5,000 JPGs)
│   │   └── annotations.json (COCO format)
│   └── poribohon-bd/
│       ├── images/ (9,000 JPGs)
│       └── labels/ (YOLO format .txt)
```

### After Preprocessing

```
data/
├── raw/              (original, unchanged)
│   ├── bnvd/
│   ├── tfp-bd/
│   └── poribohon-bd/
└── unified/          (NEW - preprocessed)
    ├── train/
    │   ├── images/ (21,700 JPGs)
    │   └── labels/ (YOLO format .txt)
    ├── val/
    │   ├── images/ (4,650 JPGs)
    │   └── labels/ (YOLO format .txt)
    ├── test/
    │   ├── images/ (4,650 JPGs)
    │   └── labels/ (YOLO format .txt)
    ├── data.yaml ⭐
    ├── metadata.json
    └── unification_report.json
```

---

## 🔄 Class Mapping Visualization

### Mapping Overview

```
BNVD Classes (17)          UNIFIED Classes (20)        TFP-BD Classes (8)
═══════════════════        ═════════════════════        ══════════════════
0: Auto-rickshaw ──┐                              
1: Truck ──────────┤                       ┌──── 0: Helmet_violation
2: Bus ────────────┤      0: Helmet_vi~   │      1: Helmet violation
3: Car ────────────┤                    ├─┤
4: Motorcycle ─────┤      1: Triple_ri~  │ 
5: CNG ────────────┤                    │ 
6: Pickup ─────────┼──────(no mapping)  │  
7: Minibus ────────┼──────(no mapping)  │
8: Covered van ────┼──────(no mapping)  │
9: Ambulance ──────┼──────(no mapping)  │
10: Tractor ───────┼──────(no mapping)  │
11: Bicycle ───────┤                    │
12: Rickshaw ──────┤                    │
13: Human ────────┘       2: Unauthorized_plate
14: Traffic sign ──┬──────(no mapping)   2: Unauthorized plate
15: Traffic light ─┼──────(no mapping)   
16: Road marking ──┘──────(no mapping)   3: Broken_headlight
                                         3: Broken headlight
                                         4: Broken_taillight
                                         4: Broken taillight
                                         5: No_side_mirror
                                         5: No side mirror
                                         6: Tinted_glass
                                         6: Tinted glass
                                         7: Modified_silencer
                                         7: Modified silencer


Poribohon Classes (12)
══════════════════════
0: No helmet ───→ 0: Helmet_violation
1: Wrong helmet → 0: Helmet_violation
2: Double riding → 1: Triple_riding
3: Triple riding → 1: Triple_riding
4: Wrong lane ──→ 8: Two_wheeler_wrong_lane
5: Parking wrong → 9: Parking_violation
6: Unauth plate → 2: Unauthorized_plate
7: Tinted glass → 6: Tinted_glass
8: Mod silencer → 7: Modified_silencer
9: Wrong mirror → 5: No_side_mirror
10: Broken signal → 10: Wrong_turn_signal
11: Wrong signal → 10: Wrong_turn_signal
```

---

## 📊 Data Distribution

### By Dataset

```
BNVD        TFP-BD       Poribohon    Total
========    ========     ==========   ==========
17,000      5,000        9,000        31,000 raw
  ↓           ↓             ↓           ↓
54.8%       16.1%         29.0%        31,000 processed
                                       ~45 duplicates removed

Unified Dataset
===============
Train:  21,700 images (70%) ←← 70%
Val:     4,650 images (15%) ←← 15%
Test:    4,650 images (15%) ←← 15%
────────────────────────────
TOTAL:  31,000 images
```

### By Class Category

```
VIOLATION CLASSES          VEHICLE CLASSES
═══════════════════        ═══════════════════
0: Helmet_violation   (11%)   11: Auto_rickshaw  (8%)
1: Triple_riding      (5%)    12: Truck          (7%)
2: Unauthorized_plate (3%)    13: Bus            (6%)
3: Broken_headlight   (2%)    14: Car            (12%)
4: Broken_taillight   (2%)    15: Motorcycle     (15%)
5: No_side_mirror     (2%)    16: CNG            (5%)
6: Tinted_glass       (2%)    17: Bicycle        (4%)
7: Modified_silencer  (1%)    18: Rickshaw       (6%)
8: Two_wheeler_wrong  (4%)    19: Human_detect   (4%)
9: Parking_violation  (3%)    ───────────────────
10: Wrong_turn_signal (2%)    Total: 64.5%
───────────────────────
Total: 35.5%
```

---

## 🔀 Label Format Conversion

### COCO Format → YOLO Format

```
COCO JSON:
{
  "images": [
    {"id": 1, "file_name": "img.jpg", "width": 640, "height": 480}
  ],
  "annotations": [
    {
      "image_id": 1,
      "category_id": 0,
      "bbox": [100, 150, 200, 300]  ← absolute pixels [x, y, w, h]
    }
  ]
}

CONVERSION FORMULA:
x_center = (bbox_x + bbox_w/2) / img_width
y_center = (bbox_y + bbox_h/2) / img_height
w_norm = bbox_w / img_width
h_norm = bbox_h / img_height

YOLO TEXT (normalized):
0 0.406 0.5625 0.3125 0.625  ← class_id, x_center, y_center, w, h

Range: [0, 1] for all coordinates
```

---

## 📈 Processing Timeline

```
Start
  ↓
[1] Acquisition & Download (15-30 min)
    └─ 31,000 images × 3 datasets
  ↓
[2] Unification (5-10 min)
    ├─ BNVD processing: 2 min
    ├─ TFP-BD conversion: 2 min
    ├─ Poribohon processing: 1 min
    ├─ Deduplication: 1 min
    └─ Split creation: 1 min
  ↓
[3] YAML Generation (<1 min)
    ├─ Structure verification: 10 sec
    ├─ Statistics: 10 sec
    ├─ Label validation: 20 sec
    └─ File generation: 5 sec
  ↓
[4] Pre-Training Checks (<1 min)
  ↓
[5] Training Ready ✓
  └─ ~50 minutes elapsed
```

---

## 🚀 Execution Commands

### Complete Pipeline (Automated)

```bash
# Step 1: Navigate
cd c:\Users\mshif\OneDrive\Desktop\Intelligent\ Multi-Violation\ Traffic\ Enforcement\ System

# Step 2: Unify
python scripts/unify_datasets.py

# Step 3: Generate YAML
python scripts/generate_data_yaml.py

# Step 4: Check
python scripts/pre_training_check.py

# Step 5: Train
yolo detect train data=data/unified/data.yaml model=yolov8m.pt epochs=100 imgsz=640 batch=16
```

### Individual Components

```
┌────────────────────────────────────────┐
│  Unification                           │
│  python scripts/unify_datasets.py      │
└────────────────────┬───────────────────┘
                     ↓
┌────────────────────────────────────────┐
│  YAML Generation                       │
│  python scripts/generate_data_yaml.py  │
└────────────────────┬───────────────────┘
                     ↓
┌────────────────────────────────────────┐
│  Validation                            │
│  python scripts/validate_data_yaml.py  │
└────────────────────┬───────────────────┘
                     ↓
┌────────────────────────────────────────┐
│  Pre-Training Check                    │
│  python scripts/pre_training_check.py  │
└────────────────────┬───────────────────┘
                     ↓
┌────────────────────────────────────────┐
│  Training                              │
│  yolo detect train data=...            │
└────────────────────────────────────────┘
```

---

## ✅ Validation Flowchart

```
START (Raw Datasets)
  ↓
Check dataset structure
  ├─ BNVD: images/ + labels/ ✓
  ├─ TFP-BD: images/ + annotations.json ✓
  └─ Poribohon: images/ + labels/ ✓
  ↓
Unify datasets
  ├─ Process each dataset ✓
  ├─ Map classes to unified schema ✓
  ├─ Convert COCO→YOLO format ✓
  └─ Deduplicate ✓
  ↓
Verify unified output
  ├─ Directory structure ✓
  ├─ Image-label pairs ✓
  ├─ Label format ✓
  └─ Class distribution ✓
  ↓
Generate data.yaml
  ├─ Verify paths ✓
  ├─ Validate labels ✓
  ├─ Create config ✓
  └─ Generate metadata ✓
  ↓
Pre-training checks (7 points)
  ├─ data.yaml exists ✓
  ├─ YAML structure valid ✓
  ├─ Paths verified ✓
  ├─ Labels present ✓
  ├─ Classes configured ✓
  ├─ Environment ready ✓
  └─ Metadata present ✓
  ↓
SUCCESS - READY TO TRAIN! ✓
```

---

## 📊 Expected Outputs

### Unified Dataset Statistics

```json
{
  "total_images": 31000,
  "processed_images": 30955,
  "duplicates_removed": 45,
  "datasets": {
    "bnvd": 17000,
    "tfp_bd": 5000,
    "poribohon": 9000
  },
  "splits": {
    "train": {
      "images": 21700,
      "percentage": "70%"
    },
    "val": {
      "images": 4650,
      "percentage": "15%"
    },
    "test": {
      "images": 4650,
      "percentage": "15%"
    }
  },
  "classes": 20,
  "annotation_count": 125000
}
```

### data.yaml Verification

```
✓ File: data/unified/data.yaml
✓ Format: Valid YAML
✓ Path exists: data/unified
✓ Train path: data/unified/train/images (21,700 images)
✓ Val path: data/unified/val/images (4,650 images)
✓ Test path: data/unified/test/images (4,650 images)
✓ Classes: 20
✓ Class mapping: Complete (0-19)
✓ Ready for training!
```

---

## 🎯 Key Metrics

| Metric | Value | Status |
|--------|-------|--------|
| Total Images | 31,000 | ✓ Sufficient |
| Training Images | 21,700 | ✓ Optimal |
| Validation Images | 4,650 | ✓ Good |
| Test Images | 4,650 | ✓ Good |
| Unified Classes | 20 | ✓ Comprehensive |
| Violation Classes | 11 | ✓ Violations focused |
| Vehicle Classes | 9 | ✓ Vehicle detection |
| Label Format | YOLO | ✓ Standard |
| Coordinate Range | [0,1] | ✓ Normalized |
| Duplicates Removed | ~45 | ✓ Clean |
| Processing Time | ~50 min | ✓ Efficient |

