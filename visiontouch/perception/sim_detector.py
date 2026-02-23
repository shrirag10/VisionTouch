"""
Ground-truth detector for simulation that uses actual object positions.

This bypasses rendering issues by projecting known 3D positions into image space.
Perfect for simulation where we have access to ground truth.
"""

import numpy as np
import pybullet as p
from typing import Optional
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


class SimulationDetector:
    """
    Ground-truth detector that uses actual 3D object positions in simulation.

    Projects object positions from 3D world space to 2D image space using
    camera intrinsics and extrinsics. Perfect accuracy for simulation.
    """

    CLASS_NAMES = [
        'mustard_bottle',
        'cracker_box',
        'banana',
        'power_drill',
        'foam_brick',
    ]

    def __init__(self, object_loader, camera):
        """
        Initialize simulation detector.

        Args:
            object_loader: YCBObjectLoader instance with loaded objects
            camera: WristCamera instance for projection
        """
        self.object_loader = object_loader
        self.camera = camera

    def detect(
        self,
        image: np.ndarray,
        image_width: int = 640,
        image_height: int = 480,
    ) -> Detection:
        """
        Detect object using ground-truth 3D position.

        Args:
            image: RGB image (not actually used, for interface compatibility)
            image_width: Image width
            image_height: Image height

        Returns:
            Detection with accurate class and pixel location
        """
        # Get all loaded objects
        if not self.object_loader.loaded_objects:
            # No objects, return center
            return Detection(
                class_id=0,
                class_name='none',
                confidence=0.0,
                center_x=0.5,
                center_y=0.5,
                pixel_x=image_width // 2,
                pixel_y=image_height // 2,
            )

        # Get camera pose
        cam_pos, cam_rot = self.camera.get_camera_pose()

        # Camera intrinsics
        fx = self.camera.fx
        fy = self.camera.fy
        cx = self.camera.cx
        cy = self.camera.cy

        # Find the object closest to image center (most likely target)
        best_detection = None
        min_dist_to_center = float('inf')

        for body_id, obj_info in self.object_loader.loaded_objects.items():
            # Get object position
            obj_pos, _ = p.getBasePositionAndOrientation(body_id)
            obj_pos = np.array(obj_pos)

            # Transform to camera frame
            # Camera frame: X right, Y down, Z forward (OpenGL convention)
            obj_in_world = obj_pos - cam_pos
            obj_in_cam = cam_rot.T @ obj_in_world

            # Check if object is in front of camera
            if obj_in_cam[2] <= 0:
                continue  # Behind camera

            # Project to image plane
            # PyBullet camera: Z is forward (into scene), X is right, Y is down
            # Standard pinhole projection
            x_img = fx * (-obj_in_cam[0] / obj_in_cam[2]) + cx
            y_img = fy * (-obj_in_cam[1] / obj_in_cam[2]) + cy

            # Check if in image bounds
            if not (0 <= x_img < image_width and 0 <= y_img < image_height):
                continue

            # Distance from image center
            center_x_px = image_width / 2
            center_y_px = image_height / 2
            dist_to_center = np.sqrt((x_img - center_x_px)**2 + (y_img - center_y_px)**2)

            # Select object closest to center (main target)
            if dist_to_center < min_dist_to_center:
                min_dist_to_center = dist_to_center

                # Compute confidence based on centrality
                max_dist = np.sqrt(center_x_px**2 + center_y_px**2)
                confidence = 1.0 - min(dist_to_center / max_dist, 1.0)
                confidence = max(0.5, confidence)  # Minimum 0.5 confidence

                best_detection = Detection(
                    class_id=obj_info['class_id'],
                    class_name=obj_info['name'],
                    confidence=confidence,
                    center_x=x_img / image_width,
                    center_y=y_img / image_height,
                    pixel_x=int(x_img),
                    pixel_y=int(y_img),
                )

        if best_detection is None:
            # No objects visible, return center
            return Detection(
                class_id=0,
                class_name='none',
                confidence=0.0,
                center_x=0.5,
                center_y=0.5,
                pixel_x=image_width // 2,
                pixel_y=image_height // 2,
            )

        return best_detection
