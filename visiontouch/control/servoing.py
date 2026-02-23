"""
Image-Based Visual Servoing (IBVS) controller.
"""

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class ServoingState:
    """Current state of the visual servoing controller."""
    error_x: float       # Pixel error in x
    error_y: float       # Pixel error in y
    error_norm: float    # Euclidean error norm
    converged: bool      # Whether target is centered
    iterations: int      # Number of iterations so far


class VisualServoing:
    """
    Image-Based Visual Servoing controller.
    
    Uses image-space error to compute end-effector velocity commands.
    Implements a simple P-controller: v = -λ * J_inv * e
    """
    
    def __init__(
        self,
        gain: float = 0.5,
        convergence_threshold: float = 10.0,
        max_iterations: int = 100,
        velocity_limit: float = 0.1,
        image_width: int = 640,
        image_height: int = 480,
    ):
        """
        Initialize visual servoing controller.
        
        Args:
            gain: Proportional gain (lambda)
            convergence_threshold: Error threshold in pixels for convergence
            max_iterations: Maximum iterations before timeout
            velocity_limit: Maximum velocity magnitude (m/s)
            image_width: Image width in pixels
            image_height: Image height in pixels
        """
        self.gain = gain
        self.convergence_threshold = convergence_threshold
        self.max_iterations = max_iterations
        self.velocity_limit = velocity_limit
        self.image_width = image_width
        self.image_height = image_height
        
        # Target: center of image
        self.target_u = image_width / 2
        self.target_v = image_height / 2
        
        # State tracking
        self.iteration = 0
        self._last_error = None
    
    def reset(self) -> None:
        """Reset controller state."""
        self.iteration = 0
        self._last_error = None
    
    def compute_error(
        self,
        current_u: float,
        current_v: float,
    ) -> Tuple[float, float, float]:
        """
        Compute image-space error.
        
        Args:
            current_u: Current object center x (pixels)
            current_v: Current object center y (pixels)
            
        Returns:
            Tuple of (error_x, error_y, error_norm)
        """
        error_x = self.target_u - current_u
        error_y = self.target_v - current_v
        error_norm = np.sqrt(error_x**2 + error_y**2)
        
        return error_x, error_y, error_norm
    
    def is_converged(self, error_norm: float) -> bool:
        """Check if error is below convergence threshold."""
        return error_norm < self.convergence_threshold
    
    def compute_image_jacobian(
        self,
        u: float,
        v: float,
        depth: float,
        fx: float,
        fy: float,
    ) -> np.ndarray:
        """
        Compute image Jacobian (interaction matrix) for a point.
        
        The image Jacobian relates camera velocity to feature velocity:
        ṡ = L * v_c
        
        Args:
            u: Point x coordinate (pixels)
            v: Point y coordinate (pixels)
            depth: Point depth (meters)
            fx: Focal length x (pixels)
            fy: Focal length y (pixels)
            
        Returns:
            Image Jacobian L (2, 6) for [vx, vy, vz, wx, wy, wz]
        """
        # Convert to normalized coordinates
        x = (u - self.image_width / 2) / fx
        y = (v - self.image_height / 2) / fy
        Z = depth
        
        # Image Jacobian (2x6)
        # [du/dt]   [-fx/Z    0     fx*x/Z   fx*x*y    -fx*(1+x²)  fx*y ] [vx]
        # [dv/dt] = [  0    -fy/Z   fy*y/Z   fy*(1+y²)  -fy*x*y   -fy*x] [vy]
        #                                                                 [vz]
        #                                                                 [wx]
        #                                                                 [wy]
        #                                                                 [wz]
        
        L = np.array([
            [-fx/Z,    0,     fx*x/Z,    fx*x*y,       -fx*(1+x*x),   fx*y],
            [   0,  -fy/Z,    fy*y/Z,    fy*(1+y*y),    -fy*x*y,     -fy*x]
        ])
        
        return L
    
    def compute_velocity(
        self,
        current_u: float,
        current_v: float,
        depth: float,
        fx: float,
        fy: float,
    ) -> Tuple[np.ndarray, ServoingState]:
        """
        Compute camera velocity command using IBVS.
        
        Args:
            current_u: Current object center x (pixels)
            current_v: Current object center y (pixels)
            depth: Object depth (meters)
            fx: Camera focal length x
            fy: Camera focal length y
            
        Returns:
            Tuple of (velocity [vx, vy, vz, wx, wy, wz], state)
        """
        self.iteration += 1
        
        # Compute error
        error_x, error_y, error_norm = self.compute_error(current_u, current_v)
        
        # Check convergence
        converged = self.is_converged(error_norm)
        
        # Create state
        state = ServoingState(
            error_x=error_x,
            error_y=error_y,
            error_norm=error_norm,
            converged=converged,
            iterations=self.iteration,
        )
        
        if converged:
            return np.zeros(6), state
        
        # Compute image Jacobian
        L = self.compute_image_jacobian(current_u, current_v, depth, fx, fy)
        
        # Error vector
        e = np.array([error_x, error_y])
        
        # Compute pseudo-inverse of Jacobian
        L_inv = np.linalg.pinv(L)
        
        # P-control: v = λ * L+ * e
        velocity = self.gain * L_inv @ e
        
        # Limit velocity magnitude
        vel_norm = np.linalg.norm(velocity[:3])
        if vel_norm > self.velocity_limit:
            velocity[:3] = velocity[:3] * (self.velocity_limit / vel_norm)
        
        self._last_error = error_norm
        
        return velocity, state
    
    def compute_simple_velocity(
        self,
        current_u: float,
        current_v: float,
    ) -> Tuple[np.ndarray, ServoingState]:
        """
        Compute simplified Cartesian velocity (no Jacobian).
        
        Uses a simple mapping: move in x/y based on image error.
        Good for initial approach when object is visible.
        
        Args:
            current_u: Current object center x (pixels)
            current_v: Current object center y (pixels)
            
        Returns:
            Tuple of (velocity [vx, vy, vz], state)
        """
        self.iteration += 1
        
        # Compute error
        error_x, error_y, error_norm = self.compute_error(current_u, current_v)
        
        # Check convergence
        converged = self.is_converged(error_norm)
        
        state = ServoingState(
            error_x=error_x,
            error_y=error_y,
            error_norm=error_norm,
            converged=converged,
            iterations=self.iteration,
        )
        
        # Always track last error
        self._last_error = error_norm
        
        if converged:
            return np.zeros(3), state
        
        # Simple proportional control in Cartesian space
        # Map image error to Cartesian velocity
        #
        # Camera orientation: pointing DOWN (EE orientation [π, 0, 0])
        # This means the image axes are mirrored relative to the robot base:
        #   Image +u (right) → Robot -Y  (so vy = -error_x)
        #   Image +v (down)  → Robot -X  (so vx = -error_y)
        #
        # error_x = target_u - current_u
        #   error_x > 0 → object is LEFT in image → in world, object is at +Y → move +Y
        #   error_x < 0 → object is RIGHT in image → in world, object is at -Y → move -Y
        # error_y = target_v - current_v
        #   error_y > 0 → object is ABOVE in image → in world, object is farther (+X) → move +X
        #   error_y < 0 → object is BELOW in image → in world, object is closer (-X) → move -X
        
        scale = 0.0005  # pixels to meters (reduced for stability)
        
        # Correct mapping for downward-pointing camera:
        vx = -self.gain * scale * error_y  # error_y<0 (below) → move forward (+x)
        vy = -self.gain * scale * error_x  # error_x<0 (right) → move right  (-y)
        vz = 0.0  # Height maintained separately
        
        velocity = np.array([vx, vy, vz])
        
        # Limit velocity
        vel_norm = np.linalg.norm(velocity)
        if vel_norm > self.velocity_limit:
            velocity = velocity * (self.velocity_limit / vel_norm)
        
        self._last_error = error_norm
        
        return velocity, state
