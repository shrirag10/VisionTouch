"""
Combined object detector using DINOv2 backbone + custom head.
"""

import torch
import numpy as np
from typing import Optional, Dict, Any
from pathlib import Path
from dataclasses import dataclass

from .backbone import DINOv2Backbone
from .head import PerceptionHead
from .detection import Detection


class ObjectDetector:
    """
    End-to-end object detector using DINOv2 + custom head.
    
    Provides detection of YCB objects with class and center location.
    """
    
    # Class names for 5 YCB objects
    CLASS_NAMES = [
        'mustard_bottle',
        'cracker_box',
        'banana',
        'power_drill',
        'foam_brick',
    ]
    
    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
    ):
        """
        Initialize object detector.
        
        Args:
            checkpoint_path: Path to trained head weights (optional)
            device: Device to run on (auto-detect if None)
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize backbone
        self.backbone = DINOv2Backbone(device=self.device)
        
        # Initialize head
        self.head = PerceptionHead(
            feature_dim=self.backbone.feature_dim,
            num_classes=len(self.CLASS_NAMES),
        )
        self.head.to(self.device)
        
        # Load checkpoint if provided
        if checkpoint_path is not None and Path(checkpoint_path).exists():
            self.load_checkpoint(checkpoint_path)
            print(f"Loaded detector checkpoint from {checkpoint_path}")
        else:
            print("Detector initialized with random head weights")
        
        self.head.eval()
    
    def load_checkpoint(self, path: str) -> None:
        """Load trained head weights."""
        checkpoint = torch.load(path, map_location=self.device)
        self.head.load_state_dict(checkpoint['head_state_dict'])
    
    def save_checkpoint(self, path: str, epoch: int = 0, loss: float = 0.0) -> None:
        """Save head weights to checkpoint."""
        torch.save({
            'epoch': epoch,
            'loss': loss,
            'head_state_dict': self.head.state_dict(),
        }, path)
    
    @torch.no_grad()
    def detect(
        self,
        image: np.ndarray,
        image_width: int = 640,
        image_height: int = 480,
    ) -> Detection:
        """
        Detect object in image.
        
        Args:
            image: RGB image (H, W, 3) uint8
            image_width: Original image width for pixel coordinate conversion
            image_height: Original image height for pixel coordinate conversion
            
        Returns:
            Detection result with class and location
        """
        # Extract features
        features = self.backbone.extract_features(image)
        features = features.unsqueeze(0)  # Add batch dim
        
        # Get predictions
        self.head.eval()
        class_ids, confidences, center_coords = self.head.predict(features)
        
        # Extract values
        class_id = class_ids[0].item()
        confidence = confidences[0].item()
        cx = center_coords[0, 0].item()
        cy = center_coords[0, 1].item()
        
        # Convert to pixel coordinates
        pixel_x = int(cx * image_width)
        pixel_y = int(cy * image_height)
        
        return Detection(
            class_id=class_id,
            class_name=self.CLASS_NAMES[class_id],
            confidence=confidence,
            center_x=cx,
            center_y=cy,
            pixel_x=pixel_x,
            pixel_y=pixel_y,
        )
    
    @torch.no_grad()
    def detect_batch(
        self,
        images: np.ndarray,
        image_width: int = 640,
        image_height: int = 480,
    ) -> list:
        """
        Detect objects in batch of images.
        
        Args:
            images: RGB images (B, H, W, 3) uint8
            image_width: Original image width
            image_height: Original image height
            
        Returns:
            List of Detection results
        """
        # Preprocess all images
        tensors = []
        for img in images:
            tensor = self.backbone.preprocess(img)
            tensors.append(tensor)
        batch = torch.stack(tensors).to(self.device)
        
        # Extract features
        features = self.backbone(batch)
        
        # Get predictions
        self.head.eval()
        class_ids, confidences, center_coords = self.head.predict(features)
        
        # Build detections
        detections = []
        for i in range(len(images)):
            class_id = class_ids[i].item()
            cx = center_coords[i, 0].item()
            cy = center_coords[i, 1].item()
            
            detections.append(Detection(
                class_id=class_id,
                class_name=self.CLASS_NAMES[class_id],
                confidence=confidences[i].item(),
                center_x=cx,
                center_y=cy,
                pixel_x=int(cx * image_width),
                pixel_y=int(cy * image_height),
            ))
        
        return detections
    
    def train_mode(self) -> None:
        """Set head to training mode."""
        self.head.train()
    
    def eval_mode(self) -> None:
        """Set head to evaluation mode."""
        self.head.eval()
