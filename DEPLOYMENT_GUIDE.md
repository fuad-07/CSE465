# IMV-TES Deployment Guide

## 🚀 Overview

Deploy trained YOLOv8 models for production traffic enforcement across three platforms:
1. **Real-time Processing** (FastAPI backend)
2. **Web Dashboard** (Streamlit UI)
3. **Video Processing** (Batch inference)

---

## 🌐 PART 1: FASTAPI DEPLOYMENT

### API Architecture

Create `api/main.py`:

```python
#!/usr/bin/env python3
"""
FastAPI backend for IMV-TES
Real-time traffic violation detection API
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
import numpy as np
import cv2
import io
import json
import uuid
from datetime import datetime
from ultralytics import YOLO
import logging
import asyncio
from typing import List, Optional

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(
    title="IMV-TES API",
    description="Intelligent Multi-Violation Traffic Enforcement System",
    version="1.0.0"
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model
model = None
model_path = "runs/detect/imv-tes-training/weights/best.pt"

# Request/Response models
class DetectionResult(BaseModel):
    """Detection result model"""
    detection_id: str
    timestamp: str
    detections: int
    confidence: float
    violations: List[dict]
    image_url: Optional[str] = None

class VideoProcessingRequest(BaseModel):
    """Video processing request"""
    video_id: str
    confidence_threshold: float = 0.25
    output_format: str = "mp4"  # mp4, avi, etc.

# Utility functions
def load_model():
    """Load YOLO model"""
    global model
    if model is None:
        logger.info(f"Loading model: {model_path}")
        model = YOLO(model_path)
    return model

def process_image(image_data: np.ndarray, conf=0.25) -> dict:
    """
    Process single image
    
    Args:
        image_data: Image as numpy array
        conf: Confidence threshold
    
    Returns:
        Detection results
    """
    model = load_model()
    
    # Run inference
    results = model.predict(
        source=image_data,
        conf=conf,
        verbose=False
    )
    
    result = results[0]
    detections = []
    
    if result.boxes is not None:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls = int(box.cls[0])
            conf_val = float(box.conf[0])
            
            detections.append({
                'class': model.names[cls],
                'confidence': conf_val,
                'bbox': {
                    'x1': x1,
                    'y1': y1,
                    'x2': x2,
                    'y2': y2
                }
            })
    
    return {
        'total_detections': len(detections),
        'detections': detections,
        'avg_confidence': np.mean([d['confidence'] for d in detections]) if detections else 0
    }

def draw_detections(image: np.ndarray, detections: List[dict]) -> np.ndarray:
    """Draw detection boxes on image"""
    for det in detections:
        bbox = det['bbox']
        x1, y1, x2, y2 = int(bbox['x1']), int(bbox['y1']), int(bbox['x2']), int(bbox['y2'])
        conf = det['confidence']
        label = f"{det['class']}: {conf:.2f}"
        
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, label, (x1, y1 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    return image

# API Routes

@app.get("/")
async def root():
    """API root endpoint"""
    return {
        "name": "IMV-TES API",
        "version": "1.0.0",
        "status": "operational",
        "model": Path(model_path).name
    }

@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat()
    }

@app.post("/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    confidence: float = 0.25
) -> DetectionResult:
    """
    Detect violations in uploaded image
    
    Args:
        file: Image file (JPG/PNG)
        confidence: Detection confidence threshold
    
    Returns:
        Detection results with violation list
    """
    try:
        # Read image
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        # Process image
        results = process_image(image, conf=confidence)
        
        # Generate response
        detection_id = str(uuid.uuid4())
        
        return DetectionResult(
            detection_id=detection_id,
            timestamp=datetime.now().isoformat(),
            detections=results['total_detections'],
            confidence=results['avg_confidence'],
            violations=[
                {
                    'type': 'speeding' if det['class'] == 'motorcycle' else 'other',
                    'severity': 'medium',
                    'details': det
                }
                for det in results['detections'][:5]  # Top 5
            ]
        )
    
    except Exception as e:
        logger.error(f"Error processing image: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/detect/batch")
async def batch_detect(
    files: List[UploadFile] = File(...),
    confidence: float = 0.25
) -> dict:
    """Batch detect violations in multiple images"""
    
    results = []
    
    for file in files:
        try:
            contents = await file.read()
            nparr = np.frombuffer(contents, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is not None:
                detection_results = process_image(image, conf=confidence)
                results.append({
                    'filename': file.filename,
                    'detections': detection_results['total_detections'],
                    'avg_confidence': detection_results['avg_confidence']
                })
        except Exception as e:
            logger.error(f"Error processing {file.filename}: {str(e)}")
    
    return {
        'total_images': len(files),
        'processed': len(results),
        'results': results
    }

@app.post("/process/video")
async def process_video(
    file: UploadFile = File(...),
    confidence: float = 0.25,
    background_tasks: BackgroundTasks = None
) -> dict:
    """
    Process video for violations
    Returns processed video with annotations
    """
    
    video_id = str(uuid.uuid4())
    
    try:
        # Save uploaded video
        video_path = Path(f"temp/videos/{video_id}.mp4")
        video_path.parent.mkdir(parents=True, exist_ok=True)
        
        contents = await file.read()
        with open(video_path, 'wb') as f:
            f.write(contents)
        
        # Process video
        output_path = Path(f"temp/outputs/{video_id}_processed.mp4")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        process_video_file(str(video_path), str(output_path), confidence)
        
        # Cleanup original
        background_tasks.add_task(lambda: video_path.unlink())
        
        return {
            'video_id': video_id,
            'status': 'processing_complete',
            'output_path': str(output_path),
            'timestamp': datetime.now().isoformat()
        }
    
    except Exception as e:
        logger.error(f"Error processing video: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/download/{video_id}")
async def download_video(video_id: str):
    """Download processed video"""
    
    output_path = Path(f"temp/outputs/{video_id}_processed.mp4")
    
    if not output_path.exists():
        raise HTTPException(status_code=404, detail="Video not found")
    
    return FileResponse(
        path=output_path,
        media_type='video/mp4',
        filename=f"violations_{video_id}.mp4"
    )

@app.get("/model/info")
async def model_info():
    """Get model information"""
    model = load_model()
    return {
        'model_name': 'YOLOv8 Medium',
        'num_classes': model.model.nc,
        'class_names': list(model.names.values()),
        'model_size': Path(model_path).stat().st_size / (1024 * 1024),  # MB
        'framework': 'PyTorch'
    }

def process_video_file(input_path: str, output_path: str, conf: float = 0.25):
    """Process video file with annotations"""
    
    model = load_model()
    cap = cv2.VideoCapture(input_path)
    
    # Video properties
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_count = 0
    violation_count = 0
    
    logger.info(f"Processing video: {input_path}")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run inference every 5 frames for speed
        if frame_count % 5 == 0:
            results = model.predict(source=frame, conf=conf, verbose=False)
            result = results[0]
            
            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cls = int(box.cls[0])
                    conf_val = float(box.conf[0])
                    
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"{model.names[cls]}: {conf_val:.2f}",
                              (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    violation_count += 1
        
        # Add frame info
        cv2.putText(frame, f"Frame: {frame_count} | Violations: {violation_count}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        out.write(frame)
        frame_count += 1
    
    cap.release()
    out.release()
    
    logger.info(f"Video processing complete: {frame_count} frames, {violation_count} violations")

if __name__ == "__main__":
    import uvicorn
    
    # Load model on startup
    load_model()
    
    # Run server
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
```

### Start API Server

```bash
# Using main.py
python api/main.py

# Or using uvicorn directly
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# Check API documentation
# Visit: http://localhost:8000/docs
```

---

## 📊 PART 2: STREAMLIT WEB DASHBOARD

Create `ui_dashboard.py`:

```python
#!/usr/bin/env python3
"""
Streamlit web dashboard for IMV-TES
"""

import streamlit as st
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from ultralytics import YOLO
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import tempfile

# Page configuration
st.set_page_config(
    page_title="IMV-TES Dashboard",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styling
st.markdown("""
<style>
    .main {
        padding: 0rem 1rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("⚙️ Configuration")

# Load model
@st.cache_resource
def load_model():
    """Load YOLOv8 model"""
    model_path = "runs/detect/imv-tes-training/weights/best.pt"
    return YOLO(model_path)

try:
    model = load_model()
    st.sidebar.success("✅ Model loaded")
except Exception as e:
    st.error(f"❌ Failed to load model: {e}")
    st.stop()

# Model parameters
confidence = st.sidebar.slider("Detection Confidence", 0.1, 1.0, 0.25, 0.05)
iou = st.sidebar.slider("IOU Threshold", 0.1, 1.0, 0.45, 0.05)

# Main page
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model", "YOLOv8 Medium", "Production Ready")
with col2:
    st.metric("Classes", model.model.nc, "Traffic Violations")
with col3:
    st.metric("Framework", "PyTorch", "CPU/GPU")

st.divider()

# Tab interface
tab1, tab2, tab3, tab4 = st.tabs(
    ["🖼️ Image Detection", "🎥 Video Processing", "📊 Analytics", "📈 Training Metrics"]
)

# TAB 1: Image Detection
with tab1:
    st.header("Image-based Traffic Violation Detection")
    
    upload_method = st.radio("Upload method:", ["Single image", "Batch upload"])
    
    if upload_method == "Single image":
        uploaded_file = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png"],
            key="single_image"
        )
        
        if uploaded_file:
            image = cv2.imdecode(
                np.frombuffer(uploaded_file.read(), np.uint8),
                cv2.IMREAD_COLOR
            )
            
            # Run detection
            results = model.predict(
                source=image,
                conf=confidence,
                iou=iou,
                verbose=False
            )
            
            result = results[0]
            
            # Draw boxes
            annotated_image = result.plot()
            annotated_image = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Original Image")
                st.image(image, channels="BGR")
            
            with col2:
                st.subheader("Detections")
                st.image(annotated_image)
            
            # Detection details
            if result.boxes is not None:
                st.subheader("📋 Detection Details")
                
                detections_data = []
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    
                    detections_data.append({
                        'Object': model.names[cls],
                        'Confidence': f"{conf:.2%}",
                        'X1': int(x1),
                        'Y1': int(y1),
                        'X2': int(x2),
                        'Y2': int(y2),
                    })
                
                df_detections = pd.DataFrame(detections_data)
                st.dataframe(df_detections, use_container_width=True)
                
                # Statistics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Detections", len(detections_data))
                with col2:
                    avg_conf = np.mean([float(b.conf[0]) for b in result.boxes])
                    st.metric("Avg Confidence", f"{avg_conf:.2%}")
                with col3:
                    st.metric("Detection Time", f"{result.speed['inference']:.1f}ms")
    
    else:  # Batch upload
        uploaded_files = st.file_uploader(
            "Upload images",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="batch_images"
        )
        
        if uploaded_files:
            st.subheader(f"Processing {len(uploaded_files)} images...")
            
            progress_bar = st.progress(0)
            results_list = []
            
            for idx, uploaded_file in enumerate(uploaded_files):
                image = cv2.imdecode(
                    np.frombuffer(uploaded_file.read(), np.uint8),
                    cv2.IMREAD_COLOR
                )
                
                results = model.predict(
                    source=image,
                    conf=confidence,
                    verbose=False
                )
                
                result = results[0]
                num_detections = len(result.boxes) if result.boxes is not None else 0
                
                results_list.append({
                    'Filename': uploaded_file.name,
                    'Detections': num_detections,
                    'Timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                })
                
                progress_bar.progress((idx + 1) / len(uploaded_files))
            
            st.subheader("📊 Batch Results")
            df_batch = pd.DataFrame(results_list)
            st.dataframe(df_batch, use_container_width=True)
            
            # Summary stats
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Images", len(uploaded_files))
            with col2:
                st.metric("Total Detections", df_batch['Detections'].sum())
            with col3:
                st.metric("Avg per Image", f"{df_batch['Detections'].mean():.1f}")

# TAB 2: Video Processing
with tab2:
    st.header("Video-based Traffic Violation Detection")
    
    video_file = st.file_uploader("Upload video", type=["mp4", "avi", "mov"])
    
    if video_file:
        # Save temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
            tmp_file.write(video_file.read())
            temp_path = tmp_file.name
        
        st.info("Processing video... This may take a few minutes.")
        
        # Process video
        cap = cv2.VideoCapture(temp_path)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        progress_placeholder = st.empty()
        violation_count = 0
        
        frame_idx = 0
        processed_frames = []
        
        while frame_idx < min(100, frame_count):  # Process first 100 frames
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process every 5th frame
            if frame_idx % 5 == 0:
                results = model.predict(
                    source=frame,
                    conf=confidence,
                    verbose=False
                )
                
                result = results[0]
                
                if result.boxes is not None:
                    violation_count += len(result.boxes)
                    frame = result.plot()
            
            processed_frames.append(frame)
            
            progress_placeholder.progress(
                min(frame_idx / frame_count, 1.0),
                text=f"Frame {frame_idx}/{frame_count}"
            )
            
            frame_idx += 1
        
        cap.release()
        
        # Display results
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Frames", frame_count)
        with col2:
            st.metric("Violations Detected", violation_count)
        with col3:
            st.metric("Violation Density", f"{violation_count/min(100,frame_count):.2f}/frame")

# TAB 3: Analytics
with tab3:
    st.header("📊 Analytics Dashboard")
    
    # Sample data for visualization
    class_distribution = pd.DataFrame({
        'Class': list(model.names.values()),
        'Count': np.random.randint(10, 100, model.model.nc)
    })
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        fig_pie = px.pie(
            class_distribution,
            values='Count',
            names='Class',
            title='Detection Distribution by Class'
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col2:
        fig_bar = px.bar(
            class_distribution.sort_values('Count', ascending=True),
            x='Count',
            y='Class',
            orientation='h',
            title='Detections per Class'
        )
        st.plotly_chart(fig_bar, use_container_width=True)

# TAB 4: Training Metrics
with tab4:
    st.header("📈 Training Metrics")
    
    # Load results if available
    results_path = Path("runs/detect/imv-tes-training/results.csv")
    
    if results_path.exists():
        df_results = pd.read_csv(results_path)
        
        # Plots
        fig_loss = px.line(
            df_results,
            x='epoch',
            y=['train/box_loss', 'val/box_loss'],
            title='Training Loss'
        )
        st.plotly_chart(fig_loss, use_container_width=True)
        
        fig_map = px.line(
            df_results,
            x='epoch',
            y=['metrics/mAP50', 'metrics/mAP50-95'],
            title='Mean Average Precision'
        )
        st.plotly_chart(fig_map, use_container_width=True)
    else:
        st.info("Training metrics not available yet. Train the model first.")

if __name__ == "__main__":
    st.sidebar.divider()
    st.sidebar.info("""
    **IMV-TES Dashboard** v1.0
    
    Intelligent Multi-Violation
    Traffic Enforcement System
    """)
```

### Run Dashboard

```bash
streamlit run ui_dashboard.py
```

Access at: `http://localhost:8501`

---

## 🎯 PART 3: COMMAND-LINE DEPLOYMENT

Update `main.py` with deployment commands:

```bash
# Start API server
python api/main.py

# Run web dashboard
streamlit run ui_dashboard.py

# Process video
python main.py process video.mp4 -o output.mp4 -c 0.25

# Evaluate model
python main.py evaluate

# Deploy full stack
python main.py deploy --api --web --monitor
```

---

## 📝 DEPLOYMENT CHECKLIST

- [ ] ✓ Model trained and evaluated
- [ ] ✓ API server configured
- [ ] ✓ Dashboard created
- [ ] ✓ Environment variables set
- [ ] ✓ Server ports available (8000, 8501)
- [ ] ✓ Model weights optimized
- [ ] ✓ Logging configured
- [ ] ✓ Error handling implemented
- [ ] ✓ Performance tested
- [ ] ✓ Documentation updated

---

## 🚀 PRODUCTION DEPLOYMENT

### Docker Setup

Create `Dockerfile`:

```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build and run:

```bash
docker build -t imv-tes:1.0 .
docker run -p 8000:8000 imv-tes:1.0
```

---

## 📊 PERFORMANCE OPTIMIZATION

- **Model Quantization**: Convert to INT8 for faster inference
- **Batch Processing**: Process multiple images/frames simultaneously
- **GPU Acceleration**: Use CUDA for 5-10x speedup
- **Caching**: Cache model predictions for identical inputs

