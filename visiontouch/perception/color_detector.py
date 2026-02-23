"""
Simple color-based object detector for fast, training-free detection.

Uses color thresholds to detect objects and compute centroids.
Much faster than SAM and doesn't require training data.
"""

import numpy as np
import cv2
from typing import Tuple
from dataclasses import dataclass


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


class ColorBasedDetector:
    """
    Fast color-based object detector using HSV color spaces.

    Matches the object colors defined in YCBObjectLoader:
    - Mustard Bottle: Bright Yellow
    - Cracker Box: Bright Red
    - Banana: Lemon Yellow
    - Power Drill: Bright Blue
    - Foam Brick: Bright Green
    """

    # Class definitions
    CLASS_NAMES = [
        'mustard_bottle',
        'cracker_box',
        'banana',
        'power_drill',
        'foam_brick',
    ]

    # HSV color ranges for each object
    # Format: (lower_bound, upper_bound) in HSV space
    COLOR_RANGES = {
        'mustard_bottle': {  # Bright Yellow
            'hsv_lower': np.array([20, 100, 150]),
            'hsv_upper': np.array([35, 255, 255]),
            'class_id': 0,
        },
        'cracker_box': {  # Bright Red
            'hsv_lower': np.array([0, 120, 150]),
            'hsv_upper': np.array([10, 255, 255]),
            'class_id': 1,
        },
        'banana': {  # Lemon Yellow (slightly different from mustard)
            'hsv_lower': np.array([22, 150, 180]),
            'hsv_upper': np.array([32, 255, 255]),
            'class_id': 2,
        },
        'power_drill': {  # Bright Blue
            'hsv_lower': np.array([100, 120, 120]),
            'hsv_upper': np.array([130, 255, 255]),
            'class_id': 3,
        },
        'foam_brick': {  # Bright Green
            'hsv_lower': np.array([50, 120, 120]),
            'hsv_upper': np.array([80, 255, 255]),
            'class_id': 4,
        },
    }

    def __init__(self, min_area: int = 500):
        """
        Initialize color detector.

        Args:
            min_area: Minimum contour area to consider as valid object
        """
        self.min_area = min_area

    def detect(
        self,
        image: np.ndarray,
        image_width: int = 640,
        image_height: int = 480,
    ) -> Detection:
        """
        Detect object in image using color matching.

        Args:
            image: RGB image (H, W, 3) uint8
            image_width: Image width for coordinate conversion
            image_height: Image height for coordinate conversion

        Returns:
            Detection result with class and location
        """
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

        best_detection = None
        best_area = 0

        # Try each color range
        for class_name, color_info in self.COLOR_RANGES.items():
            # Create mask for this color
            mask = cv2.inRange(
                hsv,
                color_info['hsv_lower'],
                color_info['hsv_upper']
            )

            # Apply morphological operations to clean up mask
            kernel = np.ones((5, 5), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

            # Find contours
            contours, _ = cv2.findContours(
                mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            # Find largest contour for this color
            for contour in contours:
                area = cv2.contourArea(contour)

                if area < self.min_area:
                    continue

                # Skip very large contours (likely background)
                if area > image_width * image_height * 0.3:
                    continue

                # This is a good candidate - check if it's the best so far
                if area > best_area:
                    # Compute centroid using moments
                    M = cv2.moments(contour)
                    if M['m00'] > 0:
                        cx = int(M['m10'] / M['m00'])
                        cy = int(M['m01'] / M['m00'])

                        # Compute confidence based on area (larger = more confident)
                        # Normalize to roughly [0.5, 1.0] range
                        confidence = min(0.5 + (area / 20000), 1.0)

                        best_detection = Detection(
                            class_id=color_info['class_id'],
                            class_name=class_name,
                            confidence=confidence,
                            center_x=cx / image_width,
                            center_y=cy / image_height,
                            pixel_x=cx,
                            pixel_y=cy,
                        )
                        best_area = area

        # If no object found, return center of image as fallback
        if best_detection is None:
            return Detection(
                class_id=0,
                class_name='unknown',
                confidence=0.0,
                center_x=0.5,
                center_y=0.5,
                pixel_x=image_width // 2,
                pixel_y=image_height // 2,
            )

        return best_detection

    def visualize_masks(self, image: np.ndarray) -> dict:
        """
        Visualize color masks for debugging.

        Args:
            image: RGB image

        Returns:
            Dictionary of {class_name: mask_image}
        """
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        masks = {}

        for class_name, color_info in self.COLOR_RANGES.items():
            mask = cv2.inRange(
                hsv,
                color_info['hsv_lower'],
                color_info['hsv_upper']
            )
            masks[class_name] = mask

        return masks
