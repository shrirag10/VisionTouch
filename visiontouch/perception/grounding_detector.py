"""
GroundingDINO-based object detector for VisionTouch.

Uses the GroundingDINO model from HuggingFace transformers for
zero-shot, text-prompted object detection. No custom training needed.
"""

import torch
import numpy as np
from typing import Optional, List
from dataclasses import dataclass, field

from .detection import Detection


# Text prompts for each YCB object (descriptive for better detection)
OBJECT_PROMPTS = {
    "mustard_bottle": "yellow bottle",
    "cracker_box": "red box",
    "banana": "yellow banana",
    "power_drill": "blue drill",
    "foam_brick": "green brick",
}

# All prompts combined for single-pass detection
ALL_PROMPTS = ". ".join(OBJECT_PROMPTS.values()) + "."


class GroundingDINODetector:
    """
    Zero-shot object detector using GroundingDINO.
    
    Detects objects by text prompt — no training data needed.
    Uses HuggingFace transformers pipeline.
    """
    
    def __init__(
        self,
        model_name: str = "IDEA-Research/grounding-dino-tiny",
        device: Optional[str] = None,
        box_threshold: float = 0.25,
        text_threshold: float = 0.20,
    ):
        """
        Initialize GroundingDINO detector.
        
        Args:
            model_name: HuggingFace model identifier
            device: Device to run on
            box_threshold: Confidence threshold for box detection
            text_threshold: Confidence threshold for text matching
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.model_name = model_name
        
        self.processor = None
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load GroundingDINO model from HuggingFace."""
        try:
            from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
            
            print(f"Loading GroundingDINO from {self.model_name}...")
            self.processor = AutoProcessor.from_pretrained(self.model_name)
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
                self.model_name
            ).to(self.device)
            self.model.eval()
            print(f"GroundingDINO loaded on {self.device}")
            
        except Exception as e:
            print(f"Failed to load GroundingDINO: {e}")
            print("Falling back to simple color-based detector")
            self.processor = None
            self.model = None
    
    def _match_object_name(self, label: str) -> tuple:
        """Match detected label to YCB object name and class_id."""
        label_lower = label.lower().strip()
        
        for i, (obj_name, prompt) in enumerate(OBJECT_PROMPTS.items()):
            prompt_words = prompt.lower().split()
            if any(word in label_lower for word in prompt_words):
                return obj_name, i
        
        return label_lower, -1
    
    @torch.no_grad()
    def detect(
        self,
        image: np.ndarray,
        image_width: int = 640,
        image_height: int = 480,
        target_object: str = None,
    ) -> Optional[Detection]:
        """
        Detect object in image.
        
        Args:
            image: RGB image (H, W, 3) uint8
            image_width: Original image width
            image_height: Original image height
            target_object: Specific object to detect (uses prompt from OBJECT_PROMPTS)
            
        Returns:
            Detection result, or None if nothing detected
        """
        if self.model is None:
            return self._fallback_detect(image, image_width, image_height)
        
        # Choose text prompt
        if target_object and target_object in OBJECT_PROMPTS:
            text = OBJECT_PROMPTS[target_object] + "."
        else:
            text = ALL_PROMPTS
        
        # Run model
        from PIL import Image
        pil_image = Image.fromarray(image)
        
        inputs = self.processor(
            images=pil_image, text=text, return_tensors="pt"
        ).to(self.device)
        
        outputs = self.model(**inputs)
        
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            box_threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[pil_image.size[::-1]],
        )
        
        if len(results) == 0 or len(results[0]["boxes"]) == 0:
            return None
        
        # Take highest confidence detection
        scores = results[0]["scores"]
        best_idx = scores.argmax().item()
        
        box = results[0]["boxes"][best_idx].cpu().numpy()
        score = scores[best_idx].item()
        label = results[0]["labels"][best_idx]
        
        # Box is [x1, y1, x2, y2]
        cx = (box[0] + box[2]) / 2
        cy = (box[1] + box[3]) / 2
        
        obj_name, class_id = self._match_object_name(label)
        
        return Detection(
            class_id=class_id,
            class_name=obj_name,
            confidence=score,
            center_x=cx / image_width,
            center_y=cy / image_height,
            pixel_x=int(cx),
            pixel_y=int(cy),
        )
    
    def _fallback_detect(
        self,
        image: np.ndarray,
        image_width: int = 640,
        image_height: int = 480,
    ) -> Optional[Detection]:
        """
        Simple color-based fallback detector when GroundingDINO isn't available.
        Looks for the most prominent non-background colored region.
        """
        h, w = image.shape[:2]
        
        # Convert to HSV for color detection
        import cv2
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        
        # Look for non-gray, non-black pixels (objects are colorful)
        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]
        
        # Object mask: saturated and bright
        mask = (saturation > 50) & (value > 50)
        
        if np.sum(mask) < 100:
            return None
        
        ys, xs = np.where(mask)
        cx = int(np.mean(xs))
        cy = int(np.mean(ys))
        
        # Scale to original image dimensions
        px = int(cx * image_width / w)
        py = int(cy * image_height / h)
        
        return Detection(
            class_id=-1,
            class_name="unknown_object",
            confidence=0.5,
            center_x=px / image_width,
            center_y=py / image_height,
            pixel_x=px,
            pixel_y=py,
        )
