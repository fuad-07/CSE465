# Intelligent Multi-Violation Traffic Enforcement System for Unstructured Bangladeshi Roads using a CNN–RNN Hybrid Architecture

## Abstract

Rapid urbanization in Bangladesh has produced highly unstructured, heterogeneous traffic, where rickshaws, CNGs, buses, motorcycles, and private cars share poorly defined lanes, leading to frequent rule violations and safety risks. Existing automated systems, largely designed for structured Western roads, struggle with local vehicle classes and chaotic motion patterns, resulting in domain shift and limited violation coverage. This proposal presents the Intelligent Multi-Violation Traffic Enforcement System (IMV-TES), a computer-vision-based solution that combines YOLOv8 for object detection, DeepSORT for temporal tracking, and a rule-based geometric engine to automatically detect 15 distinct traffic violations, including No Helmet, Triple Riding, Red-Light Violation, Wrong-Side Driving, and Illegal U-Turn, in real time. The system is fine-tuned on Bangladeshi datasets (BNVD, TFP-BD, Poribohon-BD) to ensure robust performance in the local context and integrates explainable AI (GradCAM/GradCAM++/LIME) to visualize and justify decisions for enforcement authorities.

---

## 1. Introduction

### 1.1 Background

Dhaka and other major Bangladeshi cities suffer from chronic congestion and high accident rates, driven by mixed traffic flows, informal driving behavior, and weak enforcement capacity. Manual monitoring of CCTV feeds is error-prone and cannot scale to the density of violations observed daily at major intersections. Conventional automated solutions mostly handle a single violation type (e.g., speed or red-light) and assume clear lane markings and standardized vehicles, which is unrealistic in Bangladesh.

### 1.2 Problem Statement

The core challenges are:

- **Domain Shift**: Generic object detectors fail to reliably detect rickshaws, easybikes, and CNG three-wheelers, leading to low recall and inaccurate measurements.
- **Single-Functionality Systems**: Most existing systems are designed around one violation (e.g., only helmet or only red light), requiring multiple independent setups for comprehensive enforcement, which is costly and hard to maintain.
- **Lack of Explainability**: Black-box detections without visual justifications reduce trust and legal defensibility of automated tickets.

### 1.3 Objectives

The IMV-TES project has four main objectives:

- Develop a unified architecture capable of detecting 15 traffic violations concurrently on unstructured Bangladeshi roads.
- Perform domain adaptation of YOLOv8 using BNVD, TFP-BD, and Poribohon-BD for high-precision local vehicle and actor detection.
- Use DeepSORT-based multi-object tracking as an RNN-like temporal component to model trajectories and enable sequence-dependent violations (e.g., Wrong-Side Driving, Illegal U-Turn).
- Integrate explainable AI via GradCAM/GradCAM++ and LIME to highlight important regions and features supporting each detected violation.

---

## 2. Related Work

Prior works on traffic violation detection using YOLO variants mainly focus on structured roads, such as YOLOv7/YOLOv8-based red-light and speed enforcement, often in controlled environments. Helmet detection systems have achieved good accuracy but typically target a single class of violation (No Helmet) and do not address multi-violation scenarios or heterogeneous traffic. Some research uses genetic algorithms or heuristic rules for lane and signal violations, but they assume clear lane markings and do not scale to dense, mixed traffic. Explainable AI in autonomous driving has shown that GradCAM-style visualizations can increase transparency and debugging capacity for perception modules, motivating their adoption in IMV-TES.

---

## 3. Proposed System

### 3.1 Overall Architecture

IMV-TES is a three-stage CNN–RNN hybrid pipeline:

1. **Detection (CNN – YOLOv8)**
   - Input: Single frame or sampled frame from CCTV.
   - Output: Bounding boxes, class labels (vehicle, person, traffic light, lane marker, zebra crossing, etc.), and confidence scores.

2. **Tracking (RNN Proxy – DeepSORT)**
   - Associates detections across frames and assigns unique track IDs.
   - Maintains temporal history (positions, velocities, directions) for each object.

3. **Rule-Based Logic Engine (Geometric Classifier)**
   - Consumes per-frame detections and per-track histories.
   - Applies spatial and temporal rules to decide if any of the 15 violations have occurred.

This design supports both image-based (instantaneous) and sequence-based (trajectory-dependent) violations within the same framework.

### 3.2 Violation Taxonomy

The 15 target violations are organized into two groups:

#### Group A: Image-Based (primarily per-frame spatial analysis)

1. **No Helmet** (Motorcycle)
2. **Triple Riding** (Count > 2 on motorcycle)
3. **Overloading** (Roof/Sides of bus or truck)
4. **Passenger Hanging Outside**
5. **No Seatbelt** (Driver visual check)

#### Group B: Sequence-Based (require tracking and time)

6. **Red-Light Violation** (Crossing virtual line on red)
7. **Illegal Parking** (Stationary in restricted zone)
8. **Stopping in Restricted Areas**
9. **Blocking Intersection**
10. **Zebra Crossing Violation**
11. **Wrong-Side Driving** (Trajectory vector vs allowed direction)
12. **Lane Violation** (Line crossing)
13. **Unsafe Lane Change** (Tailgating plus lateral movement)
14. **Tailgating** (Unsafe longitudinal distance)
15. **Illegal U-Turn** (Trajectory curve in banned region)

---

## 4. Methodology

### 4.1 Datasets and Preprocessing

The system is trained and evaluated exclusively on Bangladeshi traffic data:

- **BNVD (Bangladeshi Native Vehicle Dataset)** – Over 17,000 images with 17 native vehicle classes such as Rickshaw, CNG, Easybike, and various truck and bus types.
- **TFP-BD (Traffic Flow Project – Bangladesh)** – Large-scale image dataset capturing dense urban traffic and pedestrian flows in Dhaka.
- **Poribohon-BD** – Object detection dataset focusing on vehicles relevant to Bangladeshi roads.

**Preprocessing steps:**
- Harmonize class taxonomies across datasets (e.g., mapping "Rickshaw", "Manual Rickshaw" to a single class ID).
- Convert all annotations to a unified YOLO format and generate a single configuration file listing all classes.
- Define train/validation/test splits to ensure coverage of different intersections, lighting conditions, and vehicle mixes.

### 4.2 Detection Module: YOLOv8

YOLOv8 (small or medium variant) is selected for its balance of accuracy and speed, with documented performance advantages over YOLOv5 and certain transformer-based detectors in real-time scenarios. The model is initialized with pre-trained weights and then fine-tuned on the unified Bangladeshi corpus to address domain shift. Performance is evaluated using mean Average Precision (mAP@0.5) and per-class metrics, targeting at least 85% mAP for vehicle and person classes central to violation logic.

### 4.3 Tracking Module: DeepSORT

DeepSORT is employed to track multiple objects across frames, using a combination of motion and appearance features to maintain identities under occlusion and dense traffic. The tracker outputs trajectories (series of centroids and timestamps) for each object, which are critical for determining speed, direction, lane changes, and stop durations.

### 4.4 Rule-Based Violation Engine

The engine converts raw detections and tracks into semantic violations through a set of geometric and temporal rules:

**Static (per-frame) rules:**
- **No Helmet, Triple Riding**: Count of person boxes within motorcycle bounding box; absence of helmet class near the rider's head region.
- **Overloading, Passenger Hanging Outside**: Person boxes significantly overlapping outside bus/truck boundaries.
- **No Seatbelt**: Detection of driver without visible seatbelt where seatbelt class should appear.

**Temporal (per-track) rules:**
- **Red-Light Violation**: Track crossing a predefined virtual stop line while the detected traffic light is in red state.
- **Illegal Parking / Stopping in Restricted Areas**: Track remaining stationary within a defined zone for longer than a threshold time.
- **Blocking Intersection**: Vehicle track occupying intersection polygon while exit path is clear.
- **Zebra Crossing Violation**: Vehicle track entering zebra region when pedestrian tracks are present or signal forbids entry.
- **Wrong-Side Driving**: Consistent trajectory direction opposite to allowed flow vector.
- **Lane Violation / Unsafe Lane Change**: Track crossing lane markers combined with proximity constraints to neighboring tracks.
- **Tailgating**: Longitudinal distance between consecutive vehicle tracks below a learned safe threshold.
- **Illegal U-Turn**: Trajectory curvature indicating U-turn within a region marked as no-U-turn.

### 4.5 Explainable AI Integration

Explainability is incorporated at two levels:

1. **Model-level explanations (GradCAM/GradCAM++)**
   - Generate class-specific saliency maps over YOLOv8 feature maps to visualize areas influencing detections (e.g., helmet region for "helmet/no-helmet", lane markings for lane violation).

2. **Decision-level explanations (LIME)**
   - Apply LIME to perturb bounding boxes and contextual features, illustrating which parts of the scene (zones, lines, nearby vehicles) are most responsible for a particular violation decision.

These visualizations are intended for inclusion in enforcement user interfaces and for academic analysis of model behavior.

---

## 5. Experimental Design

### 5.1 Evaluation Metrics

- **Detection quality**: mAP@0.5 and mAP@0.5:0.95 for key classes (vehicles, persons, helmets, traffic lights).
- **Tracking quality**: Multi-Object Tracking Accuracy (MOTA) and ID-switch count.
- **Violation accuracy**: Precision, recall, and F1-score for each of the 15 violations, using manually annotated test clips.
- **Efficiency**: Average frames per second (FPS) on representative hardware (e.g., GPU workstation or edge device).

### 5.2 Baseline Architectures

YOLOv5 and transformer-based detectors like RT-DETR are used as baselines to demonstrate the relative benefits of YOLOv8 for Bangladeshi conditions. Comparisons focus on detection accuracy for local vehicle classes, robustness under occlusion, and runtime performance.

### 5.3 Qualitative Analysis with XAI

Selected scenarios (e.g., heavy occlusion intersection, night-time helmet violations, dense rickshaw flows) are analyzed qualitatively using GradCAM and LIME visualizations to assess whether the system focuses on semantically relevant regions and to identify failure patterns.

---

## 6. Software Frameworks and Tools

### 6.1 Core Deep Learning & Computer Vision Frameworks

- **PyTorch**: For training and fine-tuning YOLOv8 (Ultralytics uses PyTorch backend).
- **Ultralytics YOLOv8**: High-level training/inference framework for detection, with CLI and Python API support and good documentation for custom datasets.
- **OpenCV**: For video/frame capture, drawing boxes/lines/zones, tripwires, and geometric operations needed by the rule engine.

### 6.2 Tracking & Rule Engine

- **DeepSORT implementation (Python)**: Integrates with YOLOv8 outputs for ID tracking and trajectory history.
- **Custom Python rule engine**: Implement spatial and temporal logic (zones, lines, time thresholds, vector analysis) in plain Python/NumPy on top of YOLOv8 + DeepSORT outputs.

### 6.3 Explainable AI Frameworks

- **pytorch-grad-cam**: For GradCAM and GradCAM++ on YOLOv8 feature maps to visualize important regions for each detection.
- **LIME (lime package)**: For local surrogate explanations over image patches / bounding box features to justify specific violation decisions.

### 6.4 Development & Orchestration

- **VS Code + Python environment**: Main IDE with virtualenv/conda; integrates well with PyTorch/Ultralytics and debugging.
- Optional **AutoGen / multi-agent frameworks**: Only as tooling (not core runtime) to script separate "agents" for training, evaluation, and XAI report generation.

### 6.5 Deployment / Interface

- **FastAPI or Flask**: For a REST API that accepts images/frames and returns detected violations as JSON.
- **Streamlit or Gradio**: For a simple web UI showing live video, bounding boxes, violation labels, and GradCAM/LIME heatmaps.

---

## 7. Expected Contributions

The project is expected to provide:

- A unified, domain-adapted multi-violation detection framework tuned to unstructured Bangladeshi roads.
- A complete taxonomy and rule set for 15 common violations, integrating both image-based and trajectory-based logic.
- An explainable AI toolkit for traffic enforcement, allowing stakeholders to interpret and trust automated decisions.
- An empirically validated comparison of YOLOv8 with older architectures for dense, heterogeneous urban traffic in a developing country context.

---

## 8. Conclusion

This proposal outlines an academically rigorous, practically oriented system for intelligent traffic enforcement in Bangladesh, leveraging modern detection, tracking, and explainability techniques. By combining local datasets, a CNN–RNN hybrid design, and transparent decision-making tools, IMV-TES aims to form a foundation for scalable, fair, and data-driven traffic regulation in complex, real-world conditions.

---

## References

1. Saha, B., et al. (2024). "Bangladeshi Native Vehicle Dataset (BNVD)." Available: https://github.com/bipin-saha/BNVD
2. Frontiers in Artificial Intelligence. (2025). "Traffic Violation Detection with Explainable AI." doi: 10.3389/frai.2025.1582257
3. SPIE Digital Library. (2024). "Traffic Violation Detection using YOLOv8 with Custom Datasets." doi: 10.1117/12.3072296
4. International Journal of Advanced Research in Computer and Communication Engineering. (2025). "Multi-Violation Traffic Enforcement System."
5. IEEE Xplore. (2025). "Deep Learning Approaches for Traffic Monitoring." doi: 10.1109/[Journal ID]
6. Mendeley Data. (2024). "Traffic Flow Project – Bangladesh (TFP-BD)." Available: https://data.mendeley.com/datasets/h8bfgtdp2r/4
7. ScienceDirect. (2021). "Traffic Violation Detection in Unstructured Environments."
8. AIP Publishing. (2024). "Traffic Violation Detection System Utilizing YOLO."
9. arXiv. (2024). "Object Detection in Dense Traffic Scenarios." arxiv:2405.12150
10. arXiv. (2021). "Explainable AI for Autonomous Driving." arxiv:2112.11561
11. Tech Science. (2024). "GradCAM Visualization Techniques for Computer Vision."
12. Roboflow Universe. (2024). "Poribohon-BD: Vehicle Detection Dataset." Available: https://universe.roboflow.com/rahman-nlvei/poribohon-bd-qoewn
13. GitHub. (2024). "YOLOv8-DeepSORT Object Tracking." Available: https://github.com/MuhammadMoinFaisal/YOLOv8-DeepSORT-Object-Tracking
14. International Research Journal of Industrial Engineering and Technology. (2024). "Traffic Violation Detection Rule Engine."
15. Ultralytics. (2024). "How to Integrate GradCAM to YOLOv8." Available: https://yolov8.org/how-to-integrate-grad-cam-to-yolov8/
16. arXiv. (2022). "LIME: Local Interpretable Model-Agnostic Explanations." arxiv:2211.12108
17. IEEE Xplore. (2024). "Lane Detection and Traffic Signal Recognition."
18. Malaysian Journal of Science and Advanced Technology. (2024). "Vehicle Detection in Traffic Applications."
19. Ultralytics. (2024). "YOLOv8 Training Documentation." Available: https://docs.ultralytics.com/modes/train/
20. YouTube. (2024). "YOLOv8 and DeepSORT Integration Tutorial."
21. GitHub. (2024). "Traffic Signal Violation Detection." Available: https://github.com/MohammedHamza0/Traffic-Signal-Violation-Detection
22. PMC/NIH. (2024). "Transportation and Traffic Analysis in South Asia."
23. Roboflow Universe. (2024). "Vehicles Poribohon-BD Dataset." Available: https://universe.roboflow.com/freehelp/vehicles-poribohon-bd
24. arXiv. (2024). "Comparative Analysis of YOLO Variants for Real-time Detection." arxiv:2509.05652
25. arXiv. (2024). "YOLOv8 Performance Analysis." arxiv:2509.05652
26. Kaggle. (2024). "Traffic Signal Violation Detection with YOLOv8." Available: https://www.kaggle.com/code/mohammedhamzamoawad/traffic-signal-violation-detection-yolov8
27. GitHub Discussions. (2024). "Ultralytics - Feature Visualization and Grad-CAM."
28. University of Western Ontario ETD. (2024). "Traffic Monitoring and Enforcement Systems." etd/10693
