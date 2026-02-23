"""
Custom MLP head for object detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class PerceptionHead(nn.Module):
    """
    Custom MLP head for object detection.
    
    Takes DINOv2 features (384-dim) and outputs:
    - Class logits (5-way classification)
    - Center coordinates (cx, cy) in normalized [0, 1] range
    """
    
    def __init__(
        self,
        feature_dim: int = 384,
        num_classes: int = 5,
        hidden_dims: Tuple[int, int] = (256, 128),
        dropout: float = 0.3,
    ):
        """
        Initialize perception head.
        
        Args:
            feature_dim: Input feature dimension from backbone
            num_classes: Number of object classes
            hidden_dims: Hidden layer dimensions
            dropout: Dropout probability
        """
        super().__init__()
        
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        
        # Shared layers
        self.shared = nn.Sequential(
            nn.Linear(feature_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        
        # Classification head
        self.class_head = nn.Linear(hidden_dims[1], num_classes)
        
        # Localization head (center x, y)
        self.loc_head = nn.Linear(hidden_dims[1], 2)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with Xavier/He initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            features: DINOv2 features (B, 384)
            
        Returns:
            Tuple of:
                - class_logits: (B, num_classes)
                - center_coords: (B, 2) in range [0, 1]
        """
        # Shared processing
        x = self.shared(features)
        
        # Classification
        class_logits = self.class_head(x)
        
        # Localization (sigmoid to constrain to [0, 1])
        center_coords = torch.sigmoid(self.loc_head(x))
        
        return class_logits, center_coords
    
    def predict(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Make predictions with class probabilities.
        
        Args:
            features: DINOv2 features (B, 384)
            
        Returns:
            Tuple of:
                - class_ids: (B,) predicted class indices
                - confidences: (B,) prediction confidences
                - center_coords: (B, 2) in range [0, 1]
        """
        class_logits, center_coords = self.forward(features)
        
        # Softmax for probabilities
        probs = F.softmax(class_logits, dim=-1)
        confidences, class_ids = probs.max(dim=-1)
        
        return class_ids, confidences, center_coords


class DetectionLoss(nn.Module):
    """
    Combined loss for detection training.
    
    L = L_class + λ * L_loc
    """
    
    def __init__(self, loc_weight: float = 1.0):
        """
        Initialize loss function.
        
        Args:
            loc_weight: Weight for localization loss
        """
        super().__init__()
        self.loc_weight = loc_weight
        self.class_loss = nn.CrossEntropyLoss()
        self.loc_loss = nn.MSELoss()
    
    def forward(
        self,
        class_logits: torch.Tensor,
        center_coords: torch.Tensor,
        target_class: torch.Tensor,
        target_center: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute combined loss.
        
        Args:
            class_logits: Predicted class logits (B, num_classes)
            center_coords: Predicted centers (B, 2)
            target_class: Ground truth class IDs (B,)
            target_center: Ground truth centers (B, 2)
            
        Returns:
            Tuple of (total_loss, class_loss, loc_loss)
        """
        l_class = self.class_loss(class_logits, target_class)
        l_loc = self.loc_loss(center_coords, target_center)
        
        total = l_class + self.loc_weight * l_loc
        
        return total, l_class, l_loc
