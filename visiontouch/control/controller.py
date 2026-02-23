"""
Main visual servoing controller integrating perception and control.
"""

import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass
import time

from ..simulation.environment import PandaEnvironment
from ..simulation.camera import WristCamera
from .kinematics import Kinematics
from .servoing import VisualServoing, ServoingState


@dataclass
class ControllerResult:
    """Result of a servoing or pick-and-place attempt."""
    success: bool
    final_error: float
    iterations: int
    target_object: str
    detected_object: str
    final_ee_position: np.ndarray
    duration: float


class ServoingController:
    """
    Main controller integrating perception and visual servoing.
    
    Orchestrates the full pipeline:
    1. Capture image from wrist camera
    2. Detect object using detector
    3. Compute velocity via visual servoing
    4. Execute motion via IK
    
    Supports both hovering and pick-and-place modes.
    """
    
    def __init__(
        self,
        env: PandaEnvironment,
        camera: WristCamera,
        detector,  # Any detector with detect(image) method
        servoing_gain: float = 0.5,
        convergence_threshold: float = 30.0,
        max_iterations: int = 100,
        target_height: float = 0.25,
        smoothing_alpha: float = 0.3,
    ):
        """
        Initialize servoing controller.
        
        Args:
            env: PyBullet environment with Panda robot
            camera: Wrist-mounted camera
            detector: Object detector with detect() method
            servoing_gain: Proportional gain for servoing
            convergence_threshold: Error threshold in pixels
            max_iterations: Maximum servoing iterations
            target_height: Height to maintain above workspace
            smoothing_alpha: EMA smoothing factor for detections
        """
        self.env = env
        self.camera = camera
        self.detector = detector
        self.target_height = target_height
        self.smoothing_alpha = smoothing_alpha
        
        # Kinematics helper
        self.kinematics = Kinematics(
            robot_id=env.robot_id,
            ee_link=env.EE_LINK,
        )
        
        # Visual servoing controller
        self.servoing = VisualServoing(
            gain=servoing_gain,
            convergence_threshold=convergence_threshold,
            max_iterations=max_iterations,
            image_width=camera.width,
            image_height=camera.height,
        )
    
    def servo_to_object(
        self,
        target_object: str,
        object_id: int = None,
        verbose: bool = True,
    ) -> ControllerResult:
        """
        Servo the robot to hover over a target object.
        
        Uses the perception pipeline to detect the object, then
        servoing to center it in the camera view.
        
        Args:
            target_object: Name of the target object
            object_id: PyBullet body ID (needed for GT detector)
            verbose: Whether to print progress
            
        Returns:
            ControllerResult
        """
        start_time = time.time()
        self.servoing.reset()
        
        smooth_x = None
        smooth_y = None
        detected_name = ""
        final_error = float("inf")
        
        for iteration in range(self.servoing.max_iterations):
            # 1. Capture image
            rgb, depth, segmentation = self.camera.capture()
            
            # 2. Detect object — pass segmentation data for GT detector
            try:
                detection = self.detector.detect(
                    rgb, self.camera.width, self.camera.height,
                    segmentation_mask=segmentation,
                    target_body_id=object_id,
                    target_class_name=target_object,
                )
            except TypeError:
                # Detectors that don't accept segmentation kwargs
                detection = self.detector.detect(rgb, self.camera.width, self.camera.height)
            
            if detection is None:
                if verbose and iteration % 10 == 0:
                    print(f"  Iter {iteration}: No detection")
                continue
            
            # Skip zero-confidence detections (GT detector returns center with 0.0
            # when object is not visible in segmentation mask)
            if detection.confidence < 0.01:
                if verbose and iteration % 10 == 0:
                    print(f"  Iter {iteration}: Low confidence ({detection.confidence:.2f}), searching...")
                continue
            
            detected_name = detection.class_name
            px, py = detection.pixel_x, detection.pixel_y
            
            # 3. EMA smoothing
            if smooth_x is None:
                smooth_x = float(px)
                smooth_y = float(py)
            else:
                alpha = self.smoothing_alpha
                smooth_x = alpha * px + (1 - alpha) * smooth_x
                smooth_y = alpha * py + (1 - alpha) * smooth_y
            
            # 4. Compute velocity via servoing
            velocity, state = self.servoing.compute_simple_velocity(
                smooth_x, smooth_y,
            )
            final_error = state.error_norm
            
            if verbose and iteration % 5 == 0:
                print(f"  Iter {iteration}: {detected_name} ({detection.confidence:.2f}) "
                      f"at ({int(smooth_x)},{int(smooth_y)}) err={state.error_norm:.1f}px")
            
            # 5. Check convergence
            if state.converged:
                if verbose:
                    print(f"  CONVERGED at iter {iteration}, err={state.error_norm:.1f}px")
                ee_pos, _ = self.kinematics.get_ee_pose()
                return ControllerResult(
                    success=True,
                    final_error=state.error_norm,
                    iterations=iteration,
                    target_object=target_object,
                    detected_object=detected_name,
                    final_ee_position=ee_pos,
                    duration=time.time() - start_time,
                )
            
            # 6. Apply velocity to robot
            ee_pos, ee_orn = self.kinematics.get_ee_pose()
            dt = 0.1  # Time step for integration
            new_pos = ee_pos + velocity * dt
            new_pos[2] = max(new_pos[2], self.target_height)
            
            # Solve IK and move
            current_joints = self.env.get_joint_positions()
            target_joints = self.kinematics.solve_ik(new_pos, ee_orn, current_joints)
            self.env.set_joint_positions(target_joints)
            self.env.step(n_steps=50)
        
        # Failed
        ee_pos, _ = self.kinematics.get_ee_pose()
        if verbose:
            print(f"  FAILED after {self.servoing.max_iterations} iters, "
                  f"err={final_error:.1f}px")
        
        return ControllerResult(
            success=False,
            final_error=final_error,
            iterations=self.servoing.max_iterations,
            target_object=target_object,
            detected_object=detected_name,
            final_ee_position=ee_pos,
            duration=time.time() - start_time,
        )
    
    def hover_above_object(
        self,
        target_object: str,
        hover_height: float = 0.25,
        verbose: bool = True,
    ) -> ControllerResult:
        """Servo to hover directly above an object."""
        self.target_height = hover_height
        return self.servo_to_object(target_object, verbose=verbose)
