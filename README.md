# Intelligent Multi-Violation Traffic Enforcement System (IMV-TES)

An advanced computer vision system for detecting 15 different traffic violations on unstructured Bangladeshi roads using YOLOv8, DeepSORT tracking, and explainable AI techniques.

## Project Structure

```
IMV-TES/
├── Academic_Proposal.md          # Formal academic proposal
├── requirements.txt               # Python dependencies
├── setup.py                       # Package setup configuration
├── README.md                      # This file
├── .gitignore                     # Git ignore rules
│
├── src/                           # Source code
│   ├── __init__.py
│   ├── detection/                 # YOLOv8 detection module
│   ├── tracking/                  # DeepSORT tracking module
│   ├── violations/                # Violation detection engine
│   ├── xai/                       # Explainable AI (GradCAM, LIME)
│   ├── utils/                     # Utility functions
│   └── api/                       # FastAPI REST endpoints
│
├── data/                          # Data directory
│   ├── datasets/                  # Training datasets (BNVD, TFP-BD, Poribohon-BD)
│   └── results/                   # Output results
│
├── models/                        # Model weights
│   └── weights/                   # Trained model weights
│
├── configs/                       # Configuration files
│   ├── yolo_config.yaml           # YOLOv8 training config
│   ├── tracking_config.yaml       # DeepSORT config
│   └── violations_config.yaml     # Violation rules config
│
├── notebooks/                     # Jupyter notebooks
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_model_training.ipynb
│   ├── 03_tracking_evaluation.ipynb
│   └── 04_xai_analysis.ipynb
│
└── tests/                         # Unit tests
```

## System Components

### 1. Detection Module (YOLOv8)
- Fine-tuned on Bangladeshi traffic datasets
- Detects 17+ vehicle classes and traffic elements
- Target: 85%+ mAP on local datasets

### 2. Tracking Module (DeepSORT)
- Multi-object tracking across frames
- Trajectory history maintenance
- ID persistence for violation detection

### 3. Violation Detection Engine
- 15 distinct violations (5 image-based, 10 sequence-based)
- Rule-based geometric logic
- Real-time violation flagging

### 4. Explainable AI Integration
- **GradCAM/GradCAM++**: Visual saliency maps
- **LIME**: Local model-agnostic explanations
- Decision visualization and justification

## Installation

### Prerequisites
- Python 3.8 or higher
- CUDA 11.8+ (for GPU support, optional)
- 8GB RAM minimum (16GB recommended)
- GPU with 4GB+ VRAM (recommended for real-time processing)

### Setup Instructions

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd IMV-TES
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download pre-trained weights** (optional)
   ```bash
   python scripts/download_weights.py
   ```

## 15 Target Violations

### Group A: Image-Based (Per-Frame)
1. No Helmet (Motorcycle)
2. Triple Riding (Count > 2)
3. Overloading (Bus/Truck)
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

## Usage

### Training Detection Model
```bash
python src/detection/train.py --config configs/yolo_config.yaml
```

### Running Inference
```bash
python src/detection/infer.py --video input.mp4 --weights models/weights/yolov8.pt
```

### Web Interface (Streamlit)
```bash
streamlit run src/ui/streamlit_app.py
```

### REST API (FastAPI)
```bash
uvicorn src.api.main:app --reload --port 8000
```

## Bangladeshi Datasets

The system uses three primary datasets:

1. **BNVD** - Bangladeshi Native Vehicle Dataset
   - 17,000+ images
   - 17 native vehicle classes
   - [GitHub Link](https://github.com/bipin-saha/BNVD)

2. **TFP-BD** - Traffic Flow Project Bangladesh
   - Large-scale urban traffic data
   - Dense intersection scenarios
   - [Mendeley Link](https://data.mendeley.com/datasets/h8bfgtdp2r/4)

3. **Poribohon-BD** - Vehicle Detection Dataset
   - Bangladeshi road-specific annotations
   - [Roboflow Link](https://universe.roboflow.com/rahman-nlvei/poribohon-bd-qoewn)

## Configuration

Edit configuration files in `configs/` directory:

- `yolo_config.yaml` - YOLOv8 training parameters
- `tracking_config.yaml` - DeepSORT thresholds
- `violations_config.yaml` - Violation rule thresholds

## Model Performance Targets

- **Detection mAP**: 85%+ (vehicles), 80%+ (helmets)
- **Tracking MOTA**: 75%+
- **Violation F1-Score**: 80%+ per violation type
- **Real-Time FPS**: 15-30 FPS on GPU

## Framework Stack

- **Detection**: PyTorch + Ultralytics YOLOv8
- **Tracking**: DeepSORT + OpenCV
- **XAI**: pytorch-grad-cam + LIME
- **API**: FastAPI + Uvicorn
- **UI**: Streamlit + Plotly
- **Development**: VS Code + Jupyter

## Testing

Run unit tests:
```bash
pytest tests/ -v
```

Run with coverage:
```bash
pytest tests/ --cov=src --cov-report=html
```

## Documentation

- [Academic Proposal](Academic_Proposal.md) - Detailed research proposal
- [API Documentation](docs/api.md) - REST API endpoints
- [Configuration Guide](docs/configuration.md) - Detailed config parameters
- [Violation Rules](docs/violations.md) - Rule definitions for each violation

## Key Features

✅ Multi-violation detection (15 types)
✅ Real-time processing capability
✅ Explainable AI visualization
✅ Domain adaptation for Bangladeshi roads
✅ Trajectory-based analysis
✅ REST API for integration
✅ Web-based UI with live visualization
✅ Comprehensive logging and monitoring

## Performance Considerations

- **CPU Mode**: ~2-5 FPS
- **GPU Mode (NVIDIA)**: ~15-30 FPS
- **Memory Usage**: 2-4 GB RAM, 4-6 GB VRAM
- **Model Size**: ~110 MB (YOLOv8m)

## Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open Pull Request

## License

This project is licensed under the MIT License - see LICENSE file for details.

## Citation

If you use IMV-TES in your research, please cite:

```bibtex
@project{imvtes2025,
  title={Intelligent Multi-Violation Traffic Enforcement System for Unstructured Bangladeshi Roads},
  author={IMV-TES Development Team},
  year={2025},
  url={<repository-url>}
}
```

## Acknowledgments

- BNVD dataset creators (Bipin Saha et al.)
- Bangladeshi traffic research community
- Ultralytics for YOLOv8
- DeepSORT original authors

## Support

For issues, questions, or suggestions:
- Open an Issue on GitHub
- Email: [contact-email]
- Documentation: [docs-link]

---

**Last Updated**: December 2025
**Version**: 1.0.0
**Status**: Development
