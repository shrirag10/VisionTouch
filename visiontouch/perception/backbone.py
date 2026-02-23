"""
DINOv2 backbone for feature extraction.
"""

import torch
import torch.nn as nn
from typing import Optional
import numpy as np


class DINOv2Backbone(nn.Module):
    """
    DINOv2 Vision Transformer backbone (frozen weights).
    
    Extracts 384-dimensional features from 224x224 RGB images.
    Uses the ViT-S/14 variant for efficiency.
    """
    
    def __init__(
        self,
        model_name: str = "facebook/dinov2-vits14",
        device: Optional[str] = None,
    ):
        """
        Initialize DINOv2 backbone.
        
        Args:
            model_name: HuggingFace model identifier
            device: Device to load model on (auto-detect if None)
        """
        super().__init__()
        
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load model
        self.model = self._load_model()
        self.model.eval()
        
        # Freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False
        
        # Move to device
        self.model.to(self.device)
        
        # Feature dimension
        self.feature_dim = 384  # ViT-S/14
    
    def _load_model(self) -> nn.Module:
        """Load DINOv2 model from HuggingFace or torch.hub."""
        try:
            # Try torch.hub first (faster, local caching)
            model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
            print(f"Loaded DINOv2 from torch.hub")
            return model
        except Exception as e:
            print(f"torch.hub failed: {e}, trying HuggingFace...")
            try:
                from transformers import AutoModel
                model = AutoModel.from_pretrained(self.model_name)
                print(f"Loaded DINOv2 from HuggingFace")
                return model
            except Exception as e2:
                raise RuntimeError(f"Failed to load DINOv2: {e2}")
    
    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from image batch.
        
        Args:
            x: Image tensor (B, 3, 224, 224) normalized to ImageNet stats
            
        Returns:
            Feature tensor (B, 384)
        """
        # Ensure model is in eval mode
        self.model.eval()
        
        # Move input to device
        x = x.to(self.device)
        
        # torch.hub DINOv2 - use forward directly to get CLS token
        # The model's __call__ returns the CLS token features directly
        cls_token = self.model(x)
        
        return cls_token
    
    def extract_features(self, image: np.ndarray) -> torch.Tensor:
        """
        Extract features from a single numpy image.
        
        Args:
            image: RGB image (H, W, 3) uint8
            
        Returns:
            Feature tensor (384,)
        """
        # Preprocess
        tensor = self.preprocess(image)
        tensor = tensor.unsqueeze(0)  # Add batch dim
        
        # Extract
        features = self.forward(tensor)
        
        return features.squeeze(0)
    
    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess image for DINOv2.
        
        Args:
            image: RGB image (H, W, 3) uint8
            
        Returns:
            Normalized tensor (3, 224, 224)
        """
        import cv2
        
        # Resize to 224x224
        if image.shape[:2] != (224, 224):
            image = cv2.resize(image, (224, 224))
        
        # Convert to float and normalize to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        # ImageNet normalization
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = (image - mean) / std
        
        # Convert to tensor (C, H, W)
        tensor = torch.from_numpy(image).permute(2, 0, 1).float()
        
        return tensor
