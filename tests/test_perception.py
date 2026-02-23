"""
Unit tests for perception module.
"""

import pytest
import numpy as np
import torch
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestPerceptionHead:
    """Tests for PerceptionHead class."""
    
    @pytest.fixture
    def head(self):
        """Create perception head for testing."""
        from visiontouch.perception.head import PerceptionHead
        return PerceptionHead(feature_dim=384, num_classes=5)
    
    def test_initialization(self, head):
        """Test head initializes correctly."""
        assert head.feature_dim == 384
        assert head.num_classes == 5
    
    def test_forward(self, head):
        """Test forward pass."""
        batch_size = 4
        features = torch.randn(batch_size, 384)
        
        class_logits, center_coords = head(features)
        
        assert class_logits.shape == (batch_size, 5)
        assert center_coords.shape == (batch_size, 2)
        assert (center_coords >= 0).all() and (center_coords <= 1).all()
    
    def test_predict(self, head):
        """Test prediction method."""
        features = torch.randn(2, 384)
        
        class_ids, confidences, centers = head.predict(features)
        
        assert class_ids.shape == (2,)
        assert confidences.shape == (2,)
        assert centers.shape == (2, 2)
        assert all(0 <= cid < 5 for cid in class_ids)


class TestDetectionLoss:
    """Tests for DetectionLoss class."""
    
    @pytest.fixture
    def loss_fn(self):
        """Create loss function for testing."""
        from visiontouch.perception.head import DetectionLoss
        return DetectionLoss(loc_weight=1.0)
    
    def test_forward(self, loss_fn):
        """Test loss computation."""
        batch_size = 4
        class_logits = torch.randn(batch_size, 5)
        center_coords = torch.rand(batch_size, 2)
        target_class = torch.randint(0, 5, (batch_size,))
        target_center = torch.rand(batch_size, 2)
        
        total, class_loss, loc_loss = loss_fn(
            class_logits, center_coords, target_class, target_center
        )
        
        assert total.ndim == 0  # Scalar
        assert total >= 0


class TestImageTransforms:
    """Tests for ImageTransforms class."""
    
    def test_preprocess(self):
        """Test image preprocessing."""
        from visiontouch.perception.transforms import ImageTransforms
        
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        tensor = ImageTransforms.preprocess(image, size=(224, 224))
        
        assert tensor.shape == (3, 224, 224)
        assert tensor.dtype == torch.float32
    
    def test_augment_color(self):
        """Test color augmentation."""
        from visiontouch.perception.transforms import ImageTransforms
        
        image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        augmented = ImageTransforms.augment_color(image)
        
        assert augmented.shape == image.shape
        assert augmented.dtype == np.uint8


class TestObjectDetector:
    """Tests for ObjectDetector class (without loading full model)."""
    
    def test_class_names(self):
        """Test class names are defined."""
        from visiontouch.perception.detector import ObjectDetector
        
        names = ObjectDetector.CLASS_NAMES
        assert len(names) == 5
        assert 'mustard_bottle' in names


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
