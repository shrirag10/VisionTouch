"""
SAM-based object detector for robust object segmentation and localization.

Uses Segment Anything Model (SAM) to detect objects and compute centroids.
"""

import numpy as np
from typing import Tuple, Optional, List
from dataclasses import dataclass
import torch
import cv2

# Try to import SAM
try:
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
    SAM_AVAILABLE = True
except ImportError:
    SAM_AVAILABLE = False
    print("Warning: segment-anything not installed. SAM detector unavailable.")


@dataclass
class SAMDetection:
    """Detection result from SAM."""
    pixel_x: int  # Centroid X
    pixel_y: int  # Centroid Y
    confidence: float  # Stability score
    area: int  # Mask area in pixels
    class_name: str  # Object class (estimated from color)
    mask: Optional[np.ndarray] = None  # Segmentation mask


class SAMDetector:
    """
    SAM-based object detector that segments objects and returns centroids.
    
    Uses automatic mask generation to find all objects, then selects
    the most prominent one based on area and position.
    """
    
    # Color-to-class mapping based on our object definitions
    COLOR_CLASSES = {
        'yellow': 'mustard_bottle',
        'red': 'cracker_box', 
        'green': 'foam_brick',
        'blue': 'power_drill',
        'orange': 'banana',
    }
    
    def __init__(
        self,
        checkpoint_path: str = "models/sam_vit_b.pth",
        model_type: str = "vit_b",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        points_per_side: int = 16,
        min_mask_area: int = 500,
    ):
        """
        Initialize SAM detector.
        
        Args:
            checkpoint_path: Path to SAM checkpoint
            model_type: SAM model type (vit_h, vit_l, vit_b)
            device: Device to run on
            points_per_side: Points per side for automatic generation
            min_mask_area: Minimum mask area to consider
        """
        if not SAM_AVAILABLE:
            raise ImportError("segment-anything not installed")
        
        self.device = device
        self.min_mask_area = min_mask_area
        
        print(f"Loading SAM model ({model_type}) from {checkpoint_path}...")
        sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
        sam.to(device=device)
        
        # Create automatic mask generator
        self.mask_generator = SamAutomaticMaskGenerator(
            model=sam,
            points_per_side=points_per_side,
            pred_iou_thresh=0.88,
            stability_score_thresh=0.92,
            crop_n_layers=0,  # Faster without crop layers
            min_mask_region_area=min_mask_area,
        )
        print("SAM detector initialized")
    
    def detect(
        self,
        image: np.ndarray,
        target_class: Optional[str] = None,
        return_mask: bool = False,
    ) -> SAMDetection:
        """
        Detect object in image and return centroid.
        
        Args:
            image: RGB image (H, W, 3) uint8
            target_class: Optional target class to look for
            return_mask: Whether to include mask in result
            
        Returns:
            SAMDetection with centroid and metadata
        """
        # Generate masks for all objects
        masks = self.mask_generator.generate(image)
        
        if len(masks) == 0:
            # No objects found, return center of image
            h, w = image.shape[:2]
            return SAMDetection(
                pixel_x=w // 2,
                pixel_y=h // 2,
                confidence=0.0,
                area=0,
                class_name="none",
            )
        
        # Filter and select best mask
        best_mask = self._select_best_mask(masks, image, target_class)
        
        # Compute centroid
        mask_binary = best_mask['segmentation']
        ys, xs = np.where(mask_binary)
        centroid_x = int(xs.mean())
        centroid_y = int(ys.mean())
        
        # Estimate class from color
        class_name = self._estimate_class_from_color(image, mask_binary)
        
        return SAMDetection(
            pixel_x=centroid_x,
            pixel_y=centroid_y,
            confidence=best_mask['stability_score'],
            area=best_mask['area'],
            class_name=class_name,
            mask=mask_binary if return_mask else None,
        )
    
    def _select_best_mask(
        self,
        masks: List[dict],
        image: np.ndarray,
        target_class: Optional[str] = None,
    ) -> dict:
        """
        Select the best mask from candidates.
        
        Excludes robot arm (large central masks) and prefers colored objects.
        """
        h, w = image.shape[:2]
        center_x, center_y = w // 2, h // 2
        
        scored_masks = []
        for mask in masks:
            # Skip small masks
            if mask['area'] < self.min_mask_area:
                continue
            
            # Skip very large masks (likely robot arm or background)
            if mask['area'] > 100000:  # ~1/3 of 640x480 image
                continue
            
            # Get mask centroid
            seg = mask['segmentation']
            ys, xs = np.where(seg)
            if len(xs) == 0:
                continue
            cx, cy = xs.mean(), ys.mean()
            
            # Skip masks very close to image center (likely robot arm)
            dist_to_center = np.sqrt((cx - center_x)**2 + (cy - center_y)**2)
            if dist_to_center < 30:  # Too centered = robot arm
                continue
            
            # Check if mask contains colorful pixels (not gray robot)
            masked_pixels = image[seg]
            if len(masked_pixels) > 100:
                mean_color = masked_pixels.mean(axis=0)
                r, g, b = mean_color
                # Skip gray/metallic (robot arm)
                color_range = max(r, g, b) - min(r, g, b)
                if color_range < 30:  # Grayish
                    continue
            
            # Score: prefer objects away from center with good stability
            max_dist = np.sqrt(center_x**2 + center_y**2)
            dist_score = min(dist_to_center / 100, 1.0)  # Prefer moderate distance
            area_score = min(mask['area'] / 20000, 1.0)  # Prefer medium-sized
            stability = mask['stability_score']
            
            total_score = 0.3 * dist_score + 0.3 * area_score + 0.4 * stability
            
            scored_masks.append((total_score, mask))
        
        if not scored_masks:
            # Fallback: just pick first mask that's not too large
            for m in masks:
                if m['area'] < 100000:
                    return m
            return masks[0]
        
        scored_masks.sort(key=lambda x: x[0], reverse=True)
        return scored_masks[0][1]
    
    def _estimate_class_from_color(
        self,
        image: np.ndarray,
        mask: np.ndarray,
    ) -> str:
        """Estimate object class based on dominant color in mask region."""
        # Get pixels in mask
        masked_pixels = image[mask]
        if len(masked_pixels) == 0:
            return "unknown"
        
        # Compute mean color
        mean_color = masked_pixels.mean(axis=0)  # RGB
        r, g, b = mean_color
        
        # Simple color classification
        if r > 200 and g > 180 and b < 100:
            return 'mustard_bottle'  # Yellow
        elif r > 180 and g < 100 and b < 100:
            return 'cracker_box'  # Red
        elif g > 180 and r < 100 and b < 100:
            return 'foam_brick'  # Green
        elif b > 180 and r < 100 and g < 100:
            return 'power_drill'  # Blue
        elif r > 200 and g > 150 and b < 100:
            return 'banana'  # Orange/yellow
        else:
            return 'unknown'


# Wrapper to match existing ObjectDetector interface
class SAMObjectDetector:
    """
    Wrapper around SAMDetector that matches ObjectDetector interface.
    """
    
    def __init__(self, checkpoint_path: str = "models/sam_vit_b.pth"):
        self.sam_detector = SAMDetector(checkpoint_path=checkpoint_path)
    
    def detect(
        self,
        image: np.ndarray,
        image_width: int = 640,
        image_height: int = 480,
    ):
        """Match ObjectDetector.detect() interface."""
        result = self.sam_detector.detect(image)
        
        # Compute normalized coordinates
        norm_cx = result.pixel_x / image_width
        norm_cy = result.pixel_y / image_height
        
        # Return compatible Detection object
        from .detection import Detection
        return Detection(
            class_id=0,  # Not used in class-agnostic mode
            class_name=result.class_name,
            confidence=result.confidence,
            center_x=norm_cx,
            center_y=norm_cy,
            pixel_x=result.pixel_x,
            pixel_y=result.pixel_y,
        )
