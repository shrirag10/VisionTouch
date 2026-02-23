"""
Ground-truth object detector using PyBullet's segmentation masks
with a world-to-pixel projection fallback.

Primary path:  centroid of segmentation-mask pixels.
Fallback path: project object world pos → pixel using OpenGL matrices.
"""

import numpy as np
import pybullet as p
from typing import Optional, Tuple
from .detection import Detection


CLASS_NAMES = [
    'mustard_bottle',
    'cracker_box',
    'banana',
    'power_drill',
    'foam_brick',
]
CLASS_NAME_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}


class GroundTruthDetector:
    """Object detector: segmentation mask → centroid, with projection fallback."""

    def __init__(self, camera=None):
        self.camera = camera        # WristCamera instance (for fallback)

    def detect(
        self,
        image: np.ndarray,
        image_width: int = 640,
        image_height: int = 480,
        segmentation_mask: Optional[np.ndarray] = None,
        target_body_id: Optional[int] = None,
        target_class_name: str = "unknown",
    ) -> Detection:
        class_id = CLASS_NAME_TO_ID.get(target_class_name, 0)

        # -- 1. Segmentation mask ------------------------------------- #
        if segmentation_mask is not None and target_body_id is not None:
            mask = (segmentation_mask == target_body_id)
            n = int(np.sum(mask))
            if n > 0:
                ys, xs = np.where(mask)
                cx, cy = int(np.mean(xs)), int(np.mean(ys))
                conf = min(1.0, (n / (image_width * image_height)) * 100)
                return Detection(
                    class_id=class_id, class_name=target_class_name,
                    confidence=conf,
                    center_x=cx / image_width, center_y=cy / image_height,
                    pixel_x=cx, pixel_y=cy,
                )

        # -- 2. World-to-pixel projection fallback -------------------- #
        if target_body_id is not None and self.camera is not None:
            px, py = self._project(target_body_id, image_width, image_height)
            if px is not None:
                return Detection(
                    class_id=class_id, class_name=target_class_name,
                    confidence=0.90,
                    center_x=px / image_width, center_y=py / image_height,
                    pixel_x=px, pixel_y=py,
                )

        # -- 3. Nothing found ----------------------------------------- #
        return Detection(
            class_id=class_id, class_name=target_class_name,
            confidence=0.0,
            center_x=0.5, center_y=0.5,
            pixel_x=image_width // 2, pixel_y=image_height // 2,
        )

    # ----------------------------------------------------------------- #
    def _project(self, body_id: int, w: int, h: int) -> Tuple:
        """Project body world pos to pixel coords via OpenGL matrices."""
        obj_pos, _ = p.getBasePositionAndOrientation(body_id)

        # PyBullet returns *column-major* flat lists for these matrices
        V = np.array(self.camera._compute_view_matrix(),
                     dtype=np.float64).reshape(4, 4, order='F')
        P = np.array(self.camera.projection_matrix,
                     dtype=np.float64).reshape(4, 4, order='F')

        # Homogeneous world coords
        pw = np.array([obj_pos[0], obj_pos[1], obj_pos[2], 1.0])

        # View space
        pv = V @ pw

        # Clip space
        pc = P @ pv
        if abs(pc[3]) < 1e-8:
            return None, None

        # NDC
        ndc = pc[:3] / pc[3]

        # Pixel
        px = int((ndc[0] + 1.0) * 0.5 * w)
        py = int((1.0 - ndc[1]) * 0.5 * h)

        if 0 <= px < w and 0 <= py < h:
            return px, py
        return None, None
