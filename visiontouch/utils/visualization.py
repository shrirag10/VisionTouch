"""
Visualization utilities for debugging and demo recording.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List
from dataclasses import dataclass


@dataclass
class OverlayConfig:
    """Configuration for visualization overlays."""
    crosshair_color: Tuple[int, int, int] = (0, 255, 0)
    crosshair_size: int = 20
    detection_color: Tuple[int, int, int] = (255, 0, 0)
    text_color: Tuple[int, int, int] = (255, 255, 255)
    font_scale: float = 0.6
    thickness: int = 2


class Visualizer:
    """
    Visualization utilities for VisionTouch.
    
    Provides image overlays and video recording.
    """
    
    def __init__(
        self,
        output_dir: str = "videos",
        config: Optional[OverlayConfig] = None,
    ):
        """
        Initialize visualizer.
        
        Args:
            output_dir: Directory to save recordings
            config: Visualization configuration
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or OverlayConfig()
        
        self.video_writer = None
        self.frames = []
    
    def draw_crosshair(
        self,
        image: np.ndarray,
        center: Tuple[int, int],
        color: Optional[Tuple[int, int, int]] = None,
        size: Optional[int] = None,
    ) -> np.ndarray:
        """Draw crosshair at specified location."""
        image = image.copy()
        color = color or self.config.crosshair_color
        size = size or self.config.crosshair_size
        cx, cy = center
        
        # Horizontal line
        cv2.line(image, (cx - size, cy), (cx + size, cy), color, 2)
        # Vertical line
        cv2.line(image, (cx, cy - size), (cx, cy + size), color, 2)
        # Center dot
        cv2.circle(image, (cx, cy), 3, color, -1)
        
        return image
    
    def draw_detection(
        self,
        image: np.ndarray,
        pixel_x: int,
        pixel_y: int,
        class_name: str,
        confidence: float,
    ) -> np.ndarray:
        """Draw detection overlay on image."""
        image = image.copy()
        
        # Draw detection crosshair
        cv2.drawMarker(
            image,
            (pixel_x, pixel_y),
            self.config.detection_color,
            cv2.MARKER_CROSS,
            20,
            2
        )
        
        # Draw bounding circle
        cv2.circle(image, (pixel_x, pixel_y), 30, self.config.detection_color, 2)
        
        # Draw label
        label = f"{class_name}: {confidence:.2f}"
        cv2.putText(
            image,
            label,
            (pixel_x + 10, pixel_y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            self.config.font_scale,
            self.config.text_color,
            self.config.thickness
        )
        
        return image
    
    def draw_servoing_state(
        self,
        image: np.ndarray,
        error_x: float,
        error_y: float,
        error_norm: float,
        iteration: int,
    ) -> np.ndarray:
        """Draw servoing state overlay."""
        image = image.copy()
        h, w = image.shape[:2]
        
        # Draw image center target
        center = (w // 2, h // 2)
        self.draw_crosshair(image, center, (0, 255, 255), 15)
        
        # Draw error info
        info_lines = [
            f"Iteration: {iteration}",
            f"Error: {error_norm:.1f}px",
            f"dX: {error_x:.1f} dY: {error_y:.1f}",
        ]
        
        y_offset = 30
        for line in info_lines:
            cv2.putText(
                image,
                line,
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.config.font_scale,
                self.config.text_color,
                self.config.thickness
            )
            y_offset += 25
        
        return image
    
    def start_recording(
        self,
        filename: str,
        width: int = 640,
        height: int = 480,
        fps: float = 20.0,
    ) -> None:
        """Start video recording."""
        output_path = self.output_dir / filename
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.video_writer = cv2.VideoWriter(
            str(output_path),
            fourcc,
            fps,
            (width, height)
        )
        self.frames = []
        print(f"Started recording to {output_path}")
    
    def add_frame(self, frame: np.ndarray) -> None:
        """Add frame to recording."""
        if self.video_writer is not None:
            # Convert RGB to BGR for OpenCV
            bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            self.video_writer.write(bgr_frame)
        self.frames.append(frame)
    
    def stop_recording(self) -> str:
        """Stop recording and save video."""
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
            print(f"Recording saved ({len(self.frames)} frames)")
        return str(self.output_dir)
    
    def save_image(self, image: np.ndarray, filename: str) -> str:
        """Save single image."""
        path = self.output_dir / filename
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(path), bgr)
        return str(path)
    
    def create_composite(
        self,
        images: List[np.ndarray],
        labels: List[str],
        cols: int = 3,
    ) -> np.ndarray:
        """Create composite image from multiple frames."""
        n = len(images)
        rows = (n + cols - 1) // cols
        
        # Resize all to same size
        h, w = images[0].shape[:2]
        
        composite = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
        
        for i, (img, label) in enumerate(zip(images, labels)):
            row, col = i // cols, i % cols
            y, x = row * h, col * w
            composite[y:y+h, x:x+w] = img
            
            # Add label
            cv2.putText(
                composite,
                label,
                (x + 10, y + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )
        
        return composite
