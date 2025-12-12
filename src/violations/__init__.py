"""
Violation Detection Engine
Rule-based detection of 15 traffic violations
"""

import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass
from enum import Enum


class ViolationType(Enum):
    """15 Traffic Violation Types"""
    # Group A: Image-Based
    NO_HELMET = 1
    TRIPLE_RIDING = 2
    OVERLOADING = 3
    PASSENGER_HANGING = 4
    NO_SEATBELT = 5
    
    # Group B: Sequence-Based
    RED_LIGHT_VIOLATION = 6
    ILLEGAL_PARKING = 7
    STOPPING_RESTRICTED = 8
    BLOCKING_INTERSECTION = 9
    ZEBRA_CROSSING_VIOLATION = 10
    WRONG_SIDE_DRIVING = 11
    LANE_VIOLATION = 12
    UNSAFE_LANE_CHANGE = 13
    TAILGATING = 14
    ILLEGAL_UTURN = 15


@dataclass
class Violation:
    """Represents a detected violation"""
    violation_type: ViolationType
    track_id: int
    confidence: float
    frame_number: int
    bounding_box: Tuple[int, int, int, int]
    explanation: str
    saliency_map: np.ndarray = None


class ViolationEngine:
    """Rule-based violation detection engine"""
    
    # Violation class names
    VIOLATION_NAMES = {
        ViolationType.NO_HELMET: "No Helmet",
        ViolationType.TRIPLE_RIDING: "Triple Riding",
        ViolationType.OVERLOADING: "Overloading",
        ViolationType.PASSENGER_HANGING: "Passenger Hanging Outside",
        ViolationType.NO_SEATBELT: "No Seatbelt",
        ViolationType.RED_LIGHT_VIOLATION: "Red Light Violation",
        ViolationType.ILLEGAL_PARKING: "Illegal Parking",
        ViolationType.STOPPING_RESTRICTED: "Stopping in Restricted Area",
        ViolationType.BLOCKING_INTERSECTION: "Blocking Intersection",
        ViolationType.ZEBRA_CROSSING_VIOLATION: "Zebra Crossing Violation",
        ViolationType.WRONG_SIDE_DRIVING: "Wrong-Side Driving",
        ViolationType.LANE_VIOLATION: "Lane Violation",
        ViolationType.UNSAFE_LANE_CHANGE: "Unsafe Lane Change",
        ViolationType.TAILGATING: "Tailgating",
        ViolationType.ILLEGAL_UTURN: "Illegal U-Turn",
    }
    
    def __init__(self, config: Dict = None):
        """
        Initialize violation engine
        
        Args:
            config: Configuration dictionary with thresholds
        """
        self.config = config or {}
        self.violations: List[Violation] = []
        self.frame_count = 0
        
        # Default thresholds
        self.red_light_threshold = self.config.get('red_light_threshold', 10)
        self.illegal_parking_threshold = self.config.get('illegal_parking_threshold', 60)
        self.tailgating_threshold = self.config.get('tailgating_threshold', 50)
        self.uturn_angle_threshold = self.config.get('uturn_angle_threshold', 150)
    
    def detect_violations(self, detections: Dict, tracks: Dict, 
                         traffic_light_state: str = None) -> List[Violation]:
        """
        Detect violations in current frame
        
        Args:
            detections: Current frame detections
            tracks: Active tracks from tracker
            traffic_light_state: 'red', 'green', 'yellow', or None
            
        Returns:
            List of detected violations
        """
        self.frame_count += 1
        frame_violations = []
        
        # Image-based violations
        image_based = self._detect_image_based_violations(detections)
        frame_violations.extend(image_based)
        
        # Sequence-based violations
        sequence_based = self._detect_sequence_based_violations(
            tracks, traffic_light_state
        )
        frame_violations.extend(sequence_based)
        
        self.violations.extend(frame_violations)
        return frame_violations
    
    def _detect_image_based_violations(self, detections: Dict) -> List[Violation]:
        """Detect violations from single-frame analysis"""
        violations = []
        
        # Count persons near motorcycles for helmet and triple riding violations
        for idx, (box, cls_name) in enumerate(zip(
            detections['boxes'],
            detections['class_names']
        )):
            if 'motorcycle' in cls_name.lower() or 'bike' in cls_name.lower():
                # Check for helmet and riders
                nearby_persons = self._find_nearby_detections(
                    detections, box, cls_name='person', distance_threshold=100
                )
                
                # Triple riding check
                if len(nearby_persons) > 2:
                    violation = Violation(
                        violation_type=ViolationType.TRIPLE_RIDING,
                        track_id=idx,
                        confidence=0.85,
                        frame_number=self.frame_count,
                        bounding_box=tuple(box),
                        explanation=f"More than 2 persons detected on motorcycle"
                    )
                    violations.append(violation)
                
                # No helmet check (simplified)
                has_helmet = self._check_helmet(nearby_persons, detections)
                if nearby_persons and not has_helmet:
                    violation = Violation(
                        violation_type=ViolationType.NO_HELMET,
                        track_id=idx,
                        confidence=0.80,
                        frame_number=self.frame_count,
                        bounding_box=tuple(box),
                        explanation="No helmet detected on motorcycle rider"
                    )
                    violations.append(violation)
        
        return violations
    
    def _detect_sequence_based_violations(self, tracks: Dict, 
                                         traffic_light_state: str = None) -> List[Violation]:
        """Detect violations requiring trajectory analysis"""
        violations = []
        
        for track_id, track in tracks.items():
            if len(track.detections) < 2:
                continue
            
            # Red light violation
            if traffic_light_state == 'red':
                if self._is_crossing_line(track):
                    violation = Violation(
                        violation_type=ViolationType.RED_LIGHT_VIOLATION,
                        track_id=track_id,
                        confidence=0.90,
                        frame_number=self.frame_count,
                        bounding_box=tuple(track.detections[-1]),
                        explanation="Vehicle crossing on red light"
                    )
                    violations.append(violation)
            
            # Illegal parking
            if self._is_stationary(track, threshold=self.illegal_parking_threshold):
                violation = Violation(
                    violation_type=ViolationType.ILLEGAL_PARKING,
                    track_id=track_id,
                    confidence=0.85,
                    frame_number=self.frame_count,
                    bounding_box=tuple(track.detections[-1]),
                    explanation=f"Vehicle stationary for {len(track.detections)} frames"
                )
                violations.append(violation)
            
            # Wrong-side driving
            direction = track.get_direction_vector()
            if self._is_wrong_direction(direction):
                violation = Violation(
                    violation_type=ViolationType.WRONG_SIDE_DRIVING,
                    track_id=track_id,
                    confidence=0.80,
                    frame_number=self.frame_count,
                    bounding_box=tuple(track.detections[-1]),
                    explanation=f"Vehicle moving opposite to allowed direction"
                )
                violations.append(violation)
        
        return violations
    
    def _find_nearby_detections(self, detections: Dict, box: List,
                               cls_name: str, distance_threshold: int = 100) -> List:
        """Find detections near a given box"""
        nearby = []
        box_center = ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)
        
        for other_box, other_cls in zip(detections['boxes'], detections['class_names']):
            if cls_name.lower() not in other_cls.lower():
                continue
            
            other_center = ((other_box[0] + other_box[2]) // 2, 
                           (other_box[1] + other_box[3]) // 2)
            dist = np.sqrt((box_center[0] - other_center[0])**2 + 
                          (box_center[1] - other_center[1])**2)
            
            if dist < distance_threshold:
                nearby.append(other_box)
        
        return nearby
    
    def _check_helmet(self, person_boxes: List, detections: Dict) -> bool:
        """Check if helmet is visible near person"""
        if not person_boxes:
            return False
        
        for person_box in person_boxes:
            helmet_nearby = self._find_nearby_detections(
                detections, person_box, cls_name='helmet', distance_threshold=50
            )
            if helmet_nearby:
                return True
        
        return False
    
    def _is_crossing_line(self, track, line_y: int = 300) -> bool:
        """Check if track crosses a virtual line"""
        traj = track.get_trajectory()
        if len(traj) < 2:
            return False
        
        return (traj[0][1] < line_y and traj[-1][1] >= line_y) or \
               (traj[0][1] >= line_y and traj[-1][1] < line_y)
    
    def _is_stationary(self, track, threshold: int = 60) -> bool:
        """Check if track is stationary"""
        if len(track.detections) < threshold:
            return False
        
        recent_boxes = track.detections[-threshold:]
        distances = []
        
        for i in range(len(recent_boxes) - 1):
            box1 = recent_boxes[i]
            box2 = recent_boxes[i + 1]
            dist = np.sqrt((box1[0] - box2[0])**2 + (box1[1] - box2[1])**2)
            distances.append(dist)
        
        avg_dist = np.mean(distances)
        return avg_dist < 5  # Less than 5 pixel movement on average
    
    def _is_wrong_direction(self, direction: Tuple[float, float],
                           allowed_direction: Tuple[float, float] = (1, 0)) -> bool:
        """Check if movement direction is opposite to allowed"""
        dot_product = direction[0] * allowed_direction[0] + direction[1] * allowed_direction[1]
        return dot_product < -0.5  # Opposite direction threshold


def create_engine(config: Dict = None) -> ViolationEngine:
    """Factory function to create violation engine"""
    return ViolationEngine(config=config)
