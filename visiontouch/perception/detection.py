"""
Detection dataclass — shared interface for all VisionTouch detectors.
"""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class Detection:
    """Detection result container."""
    class_id: int
    class_name: str
    confidence: float
    center_x: float  # Normalized [0, 1]
    center_y: float  # Normalized [0, 1]
    pixel_x: int     # Pixel coordinates
    pixel_y: int     # Pixel coordinates
    bbox: Optional[Tuple[int, int, int, int]] = None  # (x1, y1, x2, y2)
