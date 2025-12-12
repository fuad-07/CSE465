"""
YOLOv8 Detection Module
Handles object detection using YOLOv8 fine-tuned on Bangladeshi datasets
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict
from ultralytics import YOLO


class YOLOv8Detector:
    """YOLOv8-based object detector for traffic scene understanding"""
    
    def __init__(self, model_path: str = None, confidence: float = 0.5):
        """
        Initialize YOLOv8 detector
        
        Args:
            model_path: Path to trained weights or 'yolov8m.pt' for pretrained
            confidence: Confidence threshold for detections
        """
        self.model_path = model_path or 'yolov8m.pt'
        self.confidence = confidence
        self.model = YOLO(self.model_path)
        
    def detect(self, frame: np.ndarray, conf_threshold: float = None) -> Dict:
        """
        Detect objects in a frame
        
        Args:
            frame: Input image frame
            conf_threshold: Optional confidence threshold override
            
        Returns:
            Dictionary with detections
        """
        conf = conf_threshold or self.confidence
        results = self.model(frame, conf=conf)
        
        detections = {
            'boxes': [],
            'classes': [],
            'confidences': [],
            'class_names': []
        }
        
        if results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                detections['boxes'].append([int(x1), int(y1), int(x2), int(y2)])
                detections['classes'].append(int(box.cls[0]))
                detections['confidences'].append(float(box.conf[0]))
                detections['class_names'].append(results[0].names[int(box.cls[0])])
        
        return detections
    
    def train(self, data_yaml: str, epochs: int = 50, img_size: int = 640):
        """
        Fine-tune model on custom dataset
        
        Args:
            data_yaml: Path to dataset.yaml
            epochs: Number of training epochs
            img_size: Input image size
        """
        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=img_size,
            device=0,  # GPU device
            patience=20,
            save=True,
            verbose=True
        )
        return results
    
    def save_weights(self, save_path: str):
        """Save trained weights"""
        self.model.save(save_path)
        print(f"Model saved to {save_path}")


def create_detector(weights_path: str = None, conf: float = 0.5) -> YOLOv8Detector:
    """Factory function to create detector instance"""
    return YOLOv8Detector(model_path=weights_path, confidence=conf)
