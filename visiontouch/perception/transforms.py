"""
Image transforms and preprocessing utilities.
"""

import numpy as np
import cv2
import torch
from typing import Tuple, Optional


class ImageTransforms:
    """Image preprocessing and augmentation for training/inference."""
    
    # ImageNet normalization constants
    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
    IMAGENET_STD = np.array([0.229, 0.224, 0.225])
    
    @staticmethod
    def resize(image: np.ndarray, size: Tuple[int, int] = (224, 224)) -> np.ndarray:
        """Resize image to target size."""
        return cv2.resize(image, size)
    
    @staticmethod
    def normalize(image: np.ndarray) -> np.ndarray:
        """Normalize image to [0, 1] and apply ImageNet stats."""
        image = image.astype(np.float32) / 255.0
        image = (image - ImageTransforms.IMAGENET_MEAN) / ImageTransforms.IMAGENET_STD
        return image
    
    @staticmethod
    def to_tensor(image: np.ndarray) -> torch.Tensor:
        """Convert HWC numpy array to CHW tensor."""
        return torch.from_numpy(image).permute(2, 0, 1).float()
    
    @staticmethod
    def preprocess(image: np.ndarray, size: Tuple[int, int] = (224, 224)) -> torch.Tensor:
        """Full preprocessing pipeline: resize → normalize → tensor."""
        image = ImageTransforms.resize(image, size)
        image = ImageTransforms.normalize(image)
        return ImageTransforms.to_tensor(image)
    
    @staticmethod
    def augment_color(
        image: np.ndarray,
        brightness_range: Tuple[float, float] = (0.8, 1.2),
        saturation_range: Tuple[float, float] = (0.8, 1.2),
        hue_range: Tuple[int, int] = (-10, 10),
    ) -> np.ndarray:
        """Apply random color augmentation."""
        # Convert to HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
        
        # Adjust brightness (V channel)
        brightness = np.random.uniform(*brightness_range)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * brightness, 0, 255)
        
        # Adjust saturation (S channel)
        saturation = np.random.uniform(*saturation_range)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 255)
        
        # Adjust hue (H channel)
        hue_shift = np.random.randint(*hue_range)
        hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift) % 180
        
        # Convert back to RGB
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    
    @staticmethod
    def augment_geometric(
        image: np.ndarray,
        center: Tuple[float, float],
        rotation_range: Tuple[float, float] = (-15, 15),
        scale_range: Tuple[float, float] = (0.9, 1.1),
    ) -> Tuple[np.ndarray, Tuple[float, float]]:
        """
        Apply random rotation and scaling.
        
        Args:
            image: Input image
            center: Object center (normalized coords)
            rotation_range: Rotation range in degrees
            scale_range: Scale range
            
        Returns:
            Tuple of (augmented_image, new_center)
        """
        h, w = image.shape[:2]
        
        # Random parameters
        angle = np.random.uniform(*rotation_range)
        scale = np.random.uniform(*scale_range)
        
        # Image center
        img_center = (w / 2, h / 2)
        
        # Rotation matrix
        M = cv2.getRotationMatrix2D(img_center, angle, scale)
        
        # Warp image
        augmented = cv2.warpAffine(image, M, (w, h))
        
        # Transform center point
        cx_px, cy_px = center[0] * w, center[1] * h
        center_pt = np.array([cx_px, cy_px, 1])
        new_center_px = M @ center_pt
        new_center = (new_center_px[0] / w, new_center_px[1] / h)
        
        # Clip to valid range
        new_center = (
            np.clip(new_center[0], 0, 1),
            np.clip(new_center[1], 0, 1)
        )
        
        return augmented, new_center
    
    @staticmethod
    def add_noise(image: np.ndarray, noise_std: float = 10.0) -> np.ndarray:
        """Add Gaussian noise to image."""
        noise = np.random.normal(0, noise_std, image.shape).astype(np.float32)
        noisy = np.clip(image.astype(np.float32) + noise, 0, 255)
        return noisy.astype(np.uint8)
