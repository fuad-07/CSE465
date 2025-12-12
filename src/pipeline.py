"""
Main processing pipeline for IMV-TES
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import yaml

from src.detection import YOLOv8Detector
from src.tracking import DeepSORTTracker, Track
from src.violations import ViolationEngine, Violation
from src.xai import ExplainabilityModule
from src.utils import load_config, draw_bounding_box, draw_trajectory


class IMVTESPipeline:
    """Complete pipeline for traffic violation detection"""
    
    def __init__(self, config_dir: str = 'configs'):
        """
        Initialize pipeline
        
        Args:
            config_dir: Directory containing configuration files
        """
        self.config_dir = config_dir
        
        # Load configurations
        self.yolo_config = load_config(f'{config_dir}/yolo_config.yaml')
        self.tracking_config = load_config(f'{config_dir}/tracking_config.yaml')
        self.violations_config = load_config(f'{config_dir}/violations_config.yaml')
        
        # Initialize modules
        self.detector = YOLOv8Detector(confidence=0.5)
        self.tracker = DeepSORTTracker(
            max_age=self.tracking_config['tracking']['max_age'],
            min_hits=self.tracking_config['tracking']['min_hits']
        )
        self.violation_engine = ViolationEngine(self.violations_config)
        self.xai_module = ExplainabilityModule()
        
        self.frame_count = 0
        self.all_violations = []
    
    def process_video(self, video_path: str, output_path: Optional[str] = None,
                     draw_results: bool = True) -> List[Violation]:
        """
        Process video and detect violations
        
        Args:
            video_path: Path to input video
            output_path: Optional path to save output video
            draw_results: Whether to draw detections and violations
            
        Returns:
            List of all detected violations
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        # Video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Video writer
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, 
                                 (frame_width, frame_height))
        
        print(f"Processing video: {video_path}")
        print(f"Total frames: {total_frames}, FPS: {fps}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            self.frame_count += 1
            
            # Run detection
            detections = self.detector.detect(frame)
            
            # Update tracking
            tracks = self.tracker.update(detections)
            
            # Detect violations
            violations = self.violation_engine.detect_violations(detections, tracks)
            self.all_violations.extend(violations)
            
            # Draw results
            if draw_results:
                frame = self._draw_frame(frame, detections, tracks, violations)
            
            # Write output
            if out:
                out.write(frame)
            
            # Display
            cv2.imshow('IMV-TES', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
            if self.frame_count % 30 == 0:
                print(f"Processed {self.frame_count}/{total_frames} frames")
        
        cap.release()
        if out:
            out.release()
        cv2.destroyAllWindows()
        
        return self.all_violations
    
    def process_frame(self, frame: np.ndarray, draw_results: bool = True) -> Dict:
        """
        Process single frame
        
        Args:
            frame: Input frame
            draw_results: Whether to draw annotations
            
        Returns:
            Dictionary with detections, tracks, and violations
        """
        self.frame_count += 1
        
        # Detection
        detections = self.detector.detect(frame)
        
        # Tracking
        tracks = self.tracker.update(detections)
        
        # Violation detection
        violations = self.violation_engine.detect_violations(detections, tracks)
        self.all_violations.extend(violations)
        
        # Draw if requested
        output_frame = frame.copy()
        if draw_results:
            output_frame = self._draw_frame(frame, detections, tracks, violations)
        
        return {
            'frame': output_frame,
            'detections': detections,
            'tracks': tracks,
            'violations': violations
        }
    
    def _draw_frame(self, frame: np.ndarray, detections: Dict,
                   tracks: Dict, violations: List[Violation]) -> np.ndarray:
        """Draw detections, tracks, and violations on frame"""
        output = frame.copy()
        
        # Draw detections
        for box, label, conf in zip(detections['boxes'],
                                    detections['class_names'],
                                    detections['confidences']):
            color = (0, 255, 0) if conf > 0.7 else (0, 165, 255)
            output = draw_bounding_box(output, box, label, conf, color=color)
        
        # Draw tracks
        active_tracks = self.tracker.get_active_tracks()
        for track_id, track in active_tracks.items():
            trajectory = track.get_trajectory()
            # Draw trajectory
            output = draw_trajectory(output, trajectory, color=(255, 0, 0))
            
            # Draw track ID
            if trajectory:
                last_pt = trajectory[-1]
                cv2.putText(output, f"ID:{track_id}", 
                           (last_pt[0] - 10, last_pt[1] - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        
        # Draw violations
        for violation in violations:
            output = self.xai_module.visualize_violation_explanation(
                violation, output, method='gradcam'
            )
            
            # Draw violation info
            x1, y1, x2, y2 = violation.bounding_box
            cv2.rectangle(output, (x1, y1), (x2, y2), (0, 0, 255), 3)
            
            violation_text = f"{violation.violation_type.name}: {violation.confidence:.2f}"
            cv2.putText(output, violation_text, (x1, y1 - 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        return output
    
    def get_violation_statistics(self) -> Dict:
        """Get statistics about detected violations"""
        from collections import Counter
        
        violation_counts = Counter()
        for v in self.all_violations:
            violation_counts[v.violation_type.name] += 1
        
        return {
            'total_violations': len(self.all_violations),
            'unique_violations': len(violation_counts),
            'violation_breakdown': dict(violation_counts),
            'average_confidence': np.mean([v.confidence for v in self.all_violations])
            if self.all_violations else 0
        }


def create_pipeline(config_dir: str = 'configs') -> IMVTESPipeline:
    """Factory function to create pipeline"""
    return IMVTESPipeline(config_dir=config_dir)
