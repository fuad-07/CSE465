# 📚 IMV-TES Documentation Index

## Complete Project Documentation

This file serves as the master index for all IMV-TES documentation and resources.

---

## 📖 CORE DOCUMENTATION

### 1. **00_COMPLETE_SUMMARY.md** ⭐ START HERE
**Length**: Complete overview
**Purpose**: Project completion report and status
**Contains**: 
- What's been created
- System features
- Project statistics
- Checklist

**Read this first** to understand what's been set up.

---

### 2. **Academic_Proposal.md**
**Length**: 10 pages
**Purpose**: Formal research proposal
**Contains**:
- Abstract
- Introduction & background
- Problem statement & objectives
- Related work
- System architecture
- 15-violation taxonomy
- Methodology
- Experimental design
- Software frameworks
- Expected contributions

**Use for**: Research papers, thesis, publications

---

### 3. **README.md**
**Length**: 8 pages
**Purpose**: Comprehensive project guide
**Contains**:
- Project overview
- System components
- Installation instructions
- 15 violations list
- Usage examples
- Framework stack
- Testing guide
- Performance benchmarks

**Use for**: General users, developers

---

### 4. **QUICK_START.md**
**Length**: Quick reference
**Purpose**: Fast lookup guide
**Contains**:
- Common commands
- Command templates
- Project structure summary
- Key classes
- Violation list
- Configuration overview
- Workflow examples

**Use for**: Quick reference during development

---

## 🔧 INSTALLATION & SETUP

### 5. **SETUP_STATUS.md**
**Length**: Installation details
**Purpose**: Installation progress report
**Contains**:
- Project structure created
- Core modules implemented
- Configuration files setup
- Dependencies list
- Next steps after installation
- System requirements
- File locations

**Use for**: Understanding what's installed

---

### 6. **INSTALLATION_VERIFICATION.md**
**Length**: Verification guide
**Purpose**: Verify all dependencies installed
**Contains**:
- How to run verification
- What gets checked
- Expected output
- Troubleshooting
- Next steps after verification

**Run after pip install completes** to verify everything works.

---

## 📊 DATA PREPARATION

### 7. **DATA_PREPARATION_GUIDE.md**
**Length**: 15 pages
**Purpose**: Complete data preparation guide
**Contains**:
- Bangladeshi datasets info
  - BNVD (17,000 images)
  - TFP-BD (Dense traffic)
  - Poribohon-BD (YOLO format)
- Directory structure setup
- YOLO format conversion
- Class taxonomy
- Train/val/test splitting
- Image preprocessing
- Dataset validation
- Troubleshooting

**Use for**: Dataset preparation before training

---

## 💻 SOURCE CODE STRUCTURE

### Project Layout
```
src/
├── __init__.py                 # Package initialization
├── utils.py                    # Utility functions (300+ lines)
├── pipeline.py                 # Main pipeline (400+ lines)
├── detection/                  # YOLOv8 detection (320+ lines)
├── tracking/                   # DeepSORT tracking (350+ lines)
├── violations/                 # Violation engine (400+ lines)
└── xai/                        # Explainability (200+ lines)
```

**Total Code**: 2,000+ lines

---

## 🎯 KEY MODULES

### 1. Detection Module (src/detection/__init__.py)
**Class**: `YOLOv8Detector`
**Methods**:
- `detect(frame)` - Detect objects
- `train(dataset_yaml, epochs)` - Train model
- `save_weights(path)` - Save model

### 2. Tracking Module (src/tracking/__init__.py)
**Classes**:
- `Track` - Represents tracked object
- `DeepSORTTracker` - Multi-object tracker
**Methods**:
- `update(detections)` - Update tracker
- `get_trajectory()` - Get object path
- `get_speed()` - Calculate velocity

### 3. Violation Engine (src/violations/__init__.py)
**Classes**:
- `ViolationType` - 15 violation types enum
- `Violation` - Detected violation
- `ViolationEngine` - Detection engine
**Methods**:
- `detect_violations(detections, tracks)` - Main detection

### 4. Explainability (src/xai/__init__.py)
**Class**: `ExplainabilityModule`
**Methods**:
- `generate_gradcam_visualization()` - GradCAM
- `generate_lime_explanation()` - LIME
- `visualize_violation_explanation()` - Violation viz

### 5. Pipeline (src/pipeline.py)
**Class**: `IMVTESPipeline`
**Methods**:
- `process_video(video_path)` - Process video
- `process_frame(frame)` - Process single frame
- `get_violation_statistics()` - Get stats

---

## ⚙️ CONFIGURATION FILES

### 1. yolo_config.yaml
**Contains**:
- Training parameters (epochs, batch size)
- 20-class taxonomy
- Augmentation settings
- Learning rate schedule

### 2. tracking_config.yaml
**Contains**:
- max_age: 30 frames
- min_hits: 3 confirmations
- IoU threshold: 0.3
- Feature budget: 100

### 3. violations_config.yaml
**Contains**:
- Violation thresholds (all 15)
- Restricted zone definitions
- Geometric constraints
- Output configuration

---

## 🧪 TESTING

### Test File: tests/test_modules.py
**Contains** 20+ test cases:
- Detection module tests
- Tracking module tests
- Violation engine tests
- Explainability tests

**Run with**: `pytest tests/ -v`

---

## 🚀 CLI INTERFACE

### Main Entry: main.py

**Commands**:

1. **process** - Process video file
   ```bash
   python main.py process video.mp4 -o output.mp4
   ```

2. **train** - Train detection model
   ```bash
   python main.py train data.yaml -e 100
   ```

3. **evaluate** - Evaluate on test video
   ```bash
   python main.py evaluate video.mp4
   ```

4. **test** - Run unit tests
   ```bash
   python main.py test --coverage
   ```

5. **demo** - Run demo
   ```bash
   python main.py demo
   ```

---

## 📋 15 VIOLATIONS SUPPORTED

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

---

## 🔗 QUICK LINKS TO RESOURCES

### Bangladeshi Datasets
- **BNVD**: https://github.com/bipin-saha/BNVD
- **TFP-BD**: https://data.mendeley.com/datasets/h8bfgtdp2r/4
- **Poribohon-BD**: https://universe.roboflow.com/rahman-nlvei/poribohon-bd-qoewn

### Deep Learning Frameworks
- **PyTorch**: https://pytorch.org/
- **Ultralytics YOLO**: https://github.com/ultralytics/ultralytics
- **OpenCV**: https://opencv.org/

### Explainability
- **GradCAM**: https://github.com/jacobgil/pytorch-grad-cam
- **LIME**: https://github.com/marcotcr/lime

---

## 📊 PROJECT STATISTICS

| Metric | Value |
|--------|-------|
| Total Python Files | 10+ |
| Lines of Code | 2,000+ |
| Documentation Files | 8 |
| Configuration Files | 3 |
| Test Cases | 20+ |
| Violation Types | 15 |
| Classes Implemented | 8 |
| CLI Commands | 5 |
| Dependencies | 44 |
| Supported Datasets | 3 |

---

## 🎯 TYPICAL WORKFLOWS

### Workflow 1: Process a Video
```
1. Activate environment
   conda run -n imv-tes ...
2. Run processing
   python main.py process video.mp4
3. View results
   Output video and statistics
```

### Workflow 2: Train a Model
```
1. Download datasets (DATA_PREPARATION_GUIDE.md)
2. Prepare YOLO format
3. Create data.yaml
4. Run: python main.py train data.yaml
5. Fine-tuned model ready
```

### Workflow 3: Develop Custom Violation
```
1. Edit src/violations/__init__.py
2. Add new ViolationType
3. Implement detection logic
4. Add tests in tests/test_modules.py
5. Configure thresholds in violations_config.yaml
```

---

## ✅ VERIFICATION CHECKLIST

Before starting development:

- ✅ Read **00_COMPLETE_SUMMARY.md**
- ✅ Review **QUICK_START.md** for commands
- ✅ Run **verify_installation.py**
- ✅ Understand **Academic_Proposal.md** methodology
- ✅ Check **DATA_PREPARATION_GUIDE.md** for data
- ✅ Review **README.md** for usage
- ✅ Run **main.py demo**

---

## 📞 DOCUMENTATION LOOKUP TABLE

| Question | Document |
|----------|----------|
| What's the project about? | Academic_Proposal.md |
| How do I install it? | SETUP_STATUS.md |
| How do I use it? | README.md |
| Quick command reference? | QUICK_START.md |
| Data preparation? | DATA_PREPARATION_GUIDE.md |
| Verify installation? | INSTALLATION_VERIFICATION.md |
| Project status? | 00_COMPLETE_SUMMARY.md |
| How to extend it? | README.md + Source code |

---

## 🌟 HIGHLIGHTS

**Complete Package Includes**:
- ✅ Full-featured detection system (YOLOv8)
- ✅ Multi-object tracking (DeepSORT)
- ✅ 15 violation types
- ✅ Explainable AI integration
- ✅ End-to-end pipeline
- ✅ CLI interface
- ✅ Test suite
- ✅ 8 comprehensive guides
- ✅ Production-ready code
- ✅ Research-quality documentation

---

## 🚀 NEXT STEPS

1. **Read**: 00_COMPLETE_SUMMARY.md (this project overview)
2. **Verify**: Run verify_installation.py
3. **Learn**: Study QUICK_START.md
4. **Prepare**: Follow DATA_PREPARATION_GUIDE.md
5. **Develop**: Use README.md for detailed guidance

---

## 📝 FILE VERSIONS

- Created: December 11, 2025
- Version: 1.0.0
- Status: Complete & Ready
- Python: 3.10.19
- Environment: Conda (imv-tes)

---

**This index provides complete navigation to all IMV-TES resources.**

**Start with**: 00_COMPLETE_SUMMARY.md
**Quick reference**: QUICK_START.md
**Detailed guide**: README.md

---

*Last Updated: December 11, 2025*
*Project Status: ✅ Fully Initialized and Ready for Development*
