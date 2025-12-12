# Quick Start Guide - IMV-TES

## Environment Details

**Python Environment**: `imv-tes` (Conda)
**Python Version**: 3.10.19
**Location**: `C:\Users\mshif\anaconda3\envs\imv-tes`

## Running Commands in this Environment

### Template
```powershell
C:\Users\mshif\anaconda3\Scripts\conda.exe run -n imv-tes <command>
```

### Examples

**Python Version Check**
```powershell
C:\Users\mshif\anaconda3\Scripts\conda.exe run -n imv-tes python --version
```

**Run the Demo**
```powershell
C:\Users\mshif\anaconda3\Scripts\conda.exe run -n imv-tes python main.py demo
```

**Run Tests**
```powershell
C:\Users\mshif\anaconda3\Scripts\conda.exe run -n imv-tes pytest tests/ -v
```

**Process a Video**
```powershell
C:\Users\mshif\anaconda3\Scripts\conda.exe run -n imv-tes python main.py process C:\path\to\video.mp4 -o output.mp4
```

**Interactive Python**
```powershell
C:\Users\mshif\anaconda3\Scripts\conda.exe run -n imv-tes python
```

## Project Structure Summary

```
IMV-TES/
├── Academic_Proposal.md         - Formal research proposal
├── README.md                    - Full documentation
├── SETUP_STATUS.md              - Installation status
├── requirements.txt             - Dependencies (being installed)
├── setup.py                     - Package setup
├── main.py                      - CLI entry point
│
├── src/
│   ├── __init__.py             - Package init
│   ├── utils.py                - Utility functions
│   ├── pipeline.py             - Main pipeline
│   ├── detection/              - YOLOv8 detection
│   ├── tracking/               - DeepSORT tracking
│   ├── violations/             - Violation engine
│   └── xai/                    - Explainability
│
├── configs/
│   ├── yolo_config.yaml        - YOLO settings
│   ├── tracking_config.yaml    - Tracking settings
│   └── violations_config.yaml  - Violation rules
│
├── data/
│   ├── datasets/               - Dataset storage
│   └── results/                - Output results
│
└── tests/
    ├── __init__.py
    └── test_modules.py         - Unit tests
```

## Key Classes and Functions

### Detection (YOLOv8)
```python
from src.detection import YOLOv8Detector

detector = YOLOv8Detector(confidence=0.5)
detections = detector.detect(frame)
detector.train('data/dataset.yaml', epochs=100)
```

### Tracking (DeepSORT)
```python
from src.tracking import DeepSORTTracker

tracker = DeepSORTTracker(max_age=30, min_hits=3)
tracks = tracker.update(detections)
```

### Violation Engine
```python
from src.violations import ViolationEngine

engine = ViolationEngine()
violations = engine.detect_violations(detections, tracks)
```

### Explainability
```python
from src.xai import ExplainabilityModule

xai = ExplainabilityModule()
visualization = xai.visualize_violation_explanation(violation, frame)
```

### Full Pipeline
```python
from src.pipeline import create_pipeline

pipeline = create_pipeline('configs')
violations = pipeline.process_video('video.mp4', 'output.mp4')
stats = pipeline.get_violation_statistics()
```

## 15 Violations Implemented

### Group A: Image-Based (Per-Frame)
1. No Helmet
2. Triple Riding
3. Overloading
4. Passenger Hanging Outside
5. No Seatbelt

### Group B: Sequence-Based (Trajectory)
6. Red-Light Violation
7. Illegal Parking
8. Stopping in Restricted Areas
9. Blocking Intersection
10. Zebra Crossing Violation
11. Wrong-Side Driving
12. Lane Violation
13. Unsafe Lane Change
14. Tailgating
15. Illegal U-Turn

## Configuration Files

### YOLO Config (`configs/yolo_config.yaml`)
- Training parameters (epochs, batch size, learning rate)
- 20 class taxonomy for Bangladeshi vehicles
- Augmentation settings

### Tracking Config (`configs/tracking_config.yaml`)
- max_age: 30 frames
- min_hits: 3 detections to confirm
- IoU matching threshold: 0.3
- Feature budget: 100 tracks

### Violations Config (`configs/violations_config.yaml`)
- Thresholds for each violation type
- Restricted zones definitions
- Geometric rules and constraints

## Common Workflows

### 1. Process a Video
```powershell
C:\Users\mshif\anaconda3\Scripts\conda.exe run -n imv-tes python main.py process video.mp4 -o output.mp4
```

### 2. Train on Custom Dataset
```powershell
C:\Users\mshif\anaconda3\Scripts\conda.exe run -n imv-tes python main.py train data/dataset.yaml -e 100
```

### 3. Evaluate System
```powershell
C:\Users\mshif\anaconda3\Scripts\conda.exe run -n imv-tes python main.py evaluate test_video.mp4
```

### 4. Run Test Suite
```powershell
C:\Users\mshif\anaconda3\Scripts\conda.exe run -n imv-tes pytest tests/ -v
```

### 5. Custom Python Script
```python
# script.py
from src.pipeline import create_pipeline

pipeline = create_pipeline()
results = pipeline.process_frame(frame)
print(results)
```

Then run:
```powershell
C:\Users\mshif\anaconda3\Scripts\conda.exe run -n imv-tes python script.py
```

## Installation Progress

**Status**: Dependencies being installed (pip install in progress)

**Approximate Time**: 10-20 minutes (depending on internet speed)

**Major Downloads**:
- PyTorch: ~2.3 GB
- TorchVision: ~500 MB
- OpenCV: ~100 MB
- Other packages: ~1 GB total

Once complete, the system will be fully operational.

## Next Steps

1. ✅ Project structure created
2. ✅ All source modules implemented
3. ✅ Configuration files prepared
4. ✅ CLI interface ready
5. ⏳ Dependencies being installed
6. ⏭️ Download Bangladeshi datasets
7. ⏭️ Run demo and tests
8. ⏭️ Train models on local data

## Documentation

- **Academic Proposal**: `Academic_Proposal.md` - Full research proposal
- **README**: `README.md` - Comprehensive guide
- **This File**: `QUICK_START.md` - Quick reference
- **Setup Status**: `SETUP_STATUS.md` - Installation details

## Support

For issues or questions, refer to:
1. README.md for detailed documentation
2. Academic_Proposal.md for methodology
3. Source code comments for implementation details
4. Unit tests for usage examples

---

**Created**: December 11, 2025
**Version**: 1.0.0
**Status**: Initialization Complete, Awaiting Installation
