"""
IMV-TES: Intelligent Multi-Violation Traffic Enforcement System
Main initialization module
"""

__version__ = "1.0.0"
__author__ = "IMV-TES Development Team"

from .detection import YOLOv8Detector
from .tracking import DeepSORTTracker
from .violations import ViolationEngine
from .xai import ExplainabilityModule

__all__ = [
    'YOLOv8Detector',
    'DeepSORTTracker', 
    'ViolationEngine',
    'ExplainabilityModule'
]
