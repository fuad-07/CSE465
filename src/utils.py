"""
Utility functions and helpers
"""

import cv2
import numpy as np
from pathlib import Path
import yaml
from typing import Dict, List, Tuple


def load_config(config_path: str) -> Dict:
    """Load YAML configuration file"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def save_config(config: Dict, save_path: str):
    """Save configuration to YAML file"""
    with open(save_path, 'w') as f:
        yaml.dump(config, f)


def draw_bounding_box(frame: np.ndarray, box: List, label: str = '',
                     confidence: float = None, color: Tuple = (0, 255, 0),
                     thickness: int = 2) -> np.ndarray:
    """Draw bounding box on frame"""
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    
    if label:
        text = label
        if confidence:
            text = f"{label}: {confidence:.2f}"
        
        # Put text with background
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness_text = 1
        
        (text_width, text_height), baseline = cv2.getTextSize(
            text, font, font_scale, thickness_text
        )
        
        cv2.rectangle(
            frame,
            (x1, y1 - text_height - 10),
            (x1 + text_width + 5, y1),
            color, -1
        )
        cv2.putText(frame, text, (x1 + 3, y1 - 5),
                   font, font_scale, (255, 255, 255), thickness_text)
    
    return frame


def draw_trajectory(frame: np.ndarray, trajectory: List[Tuple],
                   color: Tuple = (0, 255, 0), thickness: int = 2) -> np.ndarray:
    """Draw trajectory path on frame"""
    if len(trajectory) < 2:
        return frame
    
    for i in range(len(trajectory) - 1):
        pt1 = trajectory[i]
        pt2 = trajectory[i + 1]
        cv2.line(frame, pt1, pt2, color, thickness)
        cv2.circle(frame, pt2, 3, color, -1)
    
    return frame


def draw_polygon(frame: np.ndarray, points: List[Tuple],
                color: Tuple = (0, 255, 0), thickness: int = 2,
                fill: bool = False) -> np.ndarray:
    """Draw polygon on frame"""
    pts = np.array(points, dtype=np.int32)
    
    if fill:
        cv2.fillPoly(frame, [pts], color)
    else:
        cv2.polylines(frame, [pts], True, color, thickness)
    
    return frame


def draw_line(frame: np.ndarray, pt1: Tuple, pt2: Tuple,
             color: Tuple = (0, 255, 0), thickness: int = 2) -> np.ndarray:
    """Draw line on frame"""
    cv2.line(frame, pt1, pt2, color, thickness)
    return frame


def calculate_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Calculate Intersection over Union"""
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    inter_xmin = max(x1_min, x2_min)
    inter_ymin = max(y1_min, y2_min)
    inter_xmax = min(x1_max, x2_max)
    inter_ymax = min(y1_max, y2_max)
    
    if inter_xmax < inter_xmin or inter_ymax < inter_ymin:
        return 0.0
    
    inter_area = (inter_xmax - inter_xmin) * (inter_ymax - inter_ymin)
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    
    union_area = box1_area + box2_area - inter_area
    return inter_area / (union_area + 1e-6)


def point_in_polygon(point: Tuple, polygon: List[Tuple]) -> bool:
    """Check if point is inside polygon using ray casting algorithm"""
    x, y = point
    n = len(polygon)
    inside = False
    
    p1x, p1y = polygon[0]
    for i in range(1, n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    
    return inside


def create_directory(path: str):
    """Create directory if it doesn't exist"""
    Path(path).mkdir(parents=True, exist_ok=True)


def get_files(directory: str, extension: str = '*') -> List[str]:
    """Get all files in directory with given extension"""
    path = Path(directory)
    return sorted([str(f) for f in path.glob(f'*.{extension}')])


def log_violation(violation_data: Dict, log_file: str):
    """Log violation to CSV file"""
    import csv
    from datetime import datetime
    
    violation_data['timestamp'] = datetime.now().isoformat()
    
    file_exists = Path(log_file).exists()
    
    with open(log_file, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=violation_data.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(violation_data)
