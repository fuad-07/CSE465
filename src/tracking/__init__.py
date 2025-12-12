"""
DeepSORT Tracking Module
Multi-object tracking across frames
"""

import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass
from collections import deque
import cv2


@dataclass
class Track:
    """Represents a tracked object"""
    track_id: int
    detections: List[np.ndarray]  # List of bboxes
    timestamps: List[float]  # Corresponding timestamps
    class_id: int
    class_name: str
    
    def get_trajectory(self) -> List[Tuple[int, int]]:
        """Get trajectory as list of (x, y) centroids"""
        trajectory = []
        for det in self.detections:
            x_center = int((det[0] + det[2]) / 2)
            y_center = int((det[1] + det[3]) / 2)
            trajectory.append((x_center, y_center))
        return trajectory
    
    def get_direction_vector(self) -> Tuple[float, float]:
        """Calculate movement direction vector"""
        if len(self.detections) < 2:
            return (0, 0)
        
        traj = self.get_trajectory()
        dx = traj[-1][0] - traj[0][0]
        dy = traj[-1][1] - traj[0][1]
        norm = np.sqrt(dx**2 + dy**2) + 1e-6
        return (dx/norm, dy/norm)
    
    def get_speed(self, frame_rate: float = 30.0) -> float:
        """Estimate speed in pixels/second"""
        if len(self.timestamps) < 2:
            return 0.0
        
        traj = self.get_trajectory()
        time_diff = self.timestamps[-1] - self.timestamps[0]
        if time_diff == 0:
            return 0.0
        
        dist = np.sqrt((traj[-1][0] - traj[0][0])**2 + (traj[-1][1] - traj[0][1])**2)
        return dist / time_diff


class DeepSORTTracker:
    """DeepSORT-based multi-object tracker"""
    
    def __init__(self, max_age: int = 30, min_hits: int = 3):
        """
        Initialize tracker
        
        Args:
            max_age: Maximum frames to keep track without detection
            min_hits: Minimum detections to confirm track
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.tracks: Dict[int, Track] = {}
        self.next_id = 0
        self.frame_count = 0
        
    def update(self, detections: Dict, frame_time: float = None) -> Dict[int, Track]:
        """
        Update tracker with new detections
        
        Args:
            detections: Dictionary with 'boxes', 'classes', 'confidences'
            frame_time: Timestamp of current frame
            
        Returns:
            Dictionary of active tracks
        """
        self.frame_count += 1
        if frame_time is None:
            frame_time = self.frame_count / 30.0  # Assume 30 FPS
        
        # Match detections to existing tracks
        matched_tracks = self._match_detections(detections)
        
        # Create new tracks for unmatched detections
        for idx, (box, cls_id, conf, cls_name) in enumerate(zip(
            detections['boxes'],
            detections['classes'],
            detections['confidences'],
            detections['class_names']
        )):
            if idx not in matched_tracks:
                self.next_id += 1
                new_track = Track(
                    track_id=self.next_id,
                    detections=[np.array(box)],
                    timestamps=[frame_time],
                    class_id=cls_id,
                    class_name=cls_name
                )
                self.tracks[self.next_id] = new_track
        
        # Remove aged-out tracks
        self.tracks = {
            tid: track for tid, track in self.tracks.items()
            if (self.frame_count - len(track.timestamps)) < self.max_age
        }
        
        return self.tracks
    
    def _match_detections(self, detections: Dict) -> Dict[int, int]:
        """
        Match detections to existing tracks using IoU
        
        Returns:
            Dictionary mapping detection index to track ID
        """
        matched = {}
        
        for track_id, track in list(self.tracks.items()):
            last_box = track.detections[-1]
            best_iou = 0
            best_det_idx = -1
            
            for det_idx, det_box in enumerate(detections['boxes']):
                if det_idx in matched.values():
                    continue
                
                iou = self._compute_iou(last_box, np.array(det_box))
                if iou > best_iou and iou > 0.3:
                    best_iou = iou
                    best_det_idx = det_idx
            
            if best_det_idx >= 0:
                matched[best_det_idx] = track_id
                track.detections.append(np.array(detections['boxes'][best_det_idx]))
                track.timestamps.append(self.frame_count / 30.0)
        
        return {v: k for k, v in matched.items()}  # Reverse mapping
    
    @staticmethod
    def _compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
        """Compute Intersection over Union"""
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
    
    def get_active_tracks(self) -> Dict[int, Track]:
        """Get confirmed active tracks"""
        return {
            tid: track for tid, track in self.tracks.items()
            if len(track.detections) >= self.min_hits
        }


def create_tracker(max_age: int = 30, min_hits: int = 3) -> DeepSORTTracker:
    """Factory function to create tracker instance"""
    return DeepSORTTracker(max_age=max_age, min_hits=min_hits)
