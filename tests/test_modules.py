"""
Test suite for IMV-TES
"""

import pytest
import numpy as np
from src.detection import YOLOv8Detector
from src.tracking import DeepSORTTracker, Track
from src.violations import ViolationEngine, ViolationType
from src.xai import ExplainabilityModule


class TestDetection:
    """Tests for YOLOv8 detector"""
    
    def test_detector_initialization(self):
        """Test detector can be initialized"""
        detector = YOLOv8Detector()
        assert detector is not None
        assert detector.confidence == 0.5
    
    def test_detector_with_custom_confidence(self):
        """Test detector with custom confidence"""
        detector = YOLOv8Detector(confidence=0.7)
        assert detector.confidence == 0.7


class TestTracking:
    """Tests for DeepSORT tracker"""
    
    def test_tracker_initialization(self):
        """Test tracker initialization"""
        tracker = DeepSORTTracker()
        assert tracker.max_age == 30
        assert tracker.min_hits == 3
    
    def test_tracker_update(self):
        """Test tracker update with detections"""
        tracker = DeepSORTTracker()
        
        detections = {
            'boxes': [[100, 100, 200, 200], [300, 300, 400, 400]],
            'classes': [0, 1],
            'confidences': [0.9, 0.85],
            'class_names': ['car', 'motorcycle']
        }
        
        tracks = tracker.update(detections)
        assert isinstance(tracks, dict)
        assert len(tracks) == 2
    
    def test_iou_calculation(self):
        """Test IoU calculation"""
        box1 = np.array([100, 100, 200, 200])
        box2 = np.array([150, 150, 250, 250])
        
        iou = DeepSORTTracker._compute_iou(box1, box2)
        assert 0 < iou < 1
    
    def test_track_trajectory(self):
        """Test track trajectory calculation"""
        track = Track(
            track_id=1,
            detections=[
                np.array([100, 100, 150, 150]),
                np.array([110, 110, 160, 160]),
                np.array([120, 120, 170, 170])
            ],
            timestamps=[0, 1, 2],
            class_id=0,
            class_name='car'
        )
        
        traj = track.get_trajectory()
        assert len(traj) == 3
        assert all(isinstance(p, tuple) for p in traj)
    
    def test_track_speed(self):
        """Test track speed calculation"""
        track = Track(
            track_id=1,
            detections=[
                np.array([100, 100, 150, 150]),
                np.array([200, 200, 250, 250])
            ],
            timestamps=[0, 1],
            class_id=0,
            class_name='car'
        )
        
        speed = track.get_speed(frame_rate=30.0)
        assert speed > 0


class TestViolationEngine:
    """Tests for violation engine"""
    
    def test_engine_initialization(self):
        """Test violation engine initialization"""
        engine = ViolationEngine()
        assert engine is not None
        assert len(engine.VIOLATION_NAMES) == 15
    
    def test_image_based_violations(self):
        """Test image-based violation detection"""
        engine = ViolationEngine()
        
        detections = {
            'boxes': [[100, 100, 200, 200], [110, 110, 130, 130]],
            'classes': [1, 2],  # motorcycle, person
            'confidences': [0.9, 0.85],
            'class_names': ['motorcycle', 'person']
        }
        
        violations = engine._detect_image_based_violations(detections)
        assert isinstance(violations, list)
    
    def test_violation_engine_detect(self):
        """Test violation detection"""
        engine = ViolationEngine()
        
        detections = {
            'boxes': [[100, 100, 200, 200]],
            'classes': [0],
            'confidences': [0.9],
            'class_names': ['car']
        }
        
        tracks = {}
        violations = engine.detect_violations(detections, tracks)
        assert isinstance(violations, list)


class TestExplainability:
    """Tests for explainability module"""
    
    def test_xai_initialization(self):
        """Test XAI module initialization"""
        xai = ExplainabilityModule()
        assert xai is not None
        assert 'gradcam' in xai.supported_methods
        assert 'lime' in xai.supported_methods


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
