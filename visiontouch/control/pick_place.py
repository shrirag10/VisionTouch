"""
Pick-and-place state machine for VisionTouch.

Implements the full pick-and-place pipeline:
  DETECT → APPROACH → DESCEND → GRASP → LIFT → MOVE → PLACE → DONE
"""

import pybullet as p
import numpy as np
import time
from enum import Enum
from typing import Optional, Tuple
from dataclasses import dataclass

_STEP_SLEEP = 0.0  # seconds per stepSimulation call; set >0 for real-time playback

from ..simulation.environment import PandaEnvironment
from ..simulation.camera import WristCamera
from .kinematics import Kinematics
from .gripper import PandaGripper
from .controller import ServoingController


class PickPlaceState(Enum):
    """States in the pick-and-place pipeline."""
    DETECT = "detect"
    APPROACH = "approach"
    DESCEND = "descend"
    GRASP = "grasp"
    LIFT = "lift"
    MOVE = "move"
    PLACE = "place"
    DONE = "done"
    FAILED = "failed"


@dataclass
class PickPlaceResult:
    """Result of a pick-and-place attempt."""
    success: bool
    object_name: str
    final_state: PickPlaceState
    grasp_success: bool
    place_success: bool
    duration: float
    error_message: str = ""


class PickPlaceController:
    """
    Orchestrates the full pick-and-place pipeline.
    
    Uses the ServoingController for visual approach,
    then executes a deterministic grasp-lift-move-place sequence.
    """
    
    def __init__(
        self,
        env: PandaEnvironment,
        camera: WristCamera,
        detector,
        servoing_gain: float = 0.3,
        convergence_threshold: float = 30.0,
        max_servo_iterations: int = 100,
        hover_height: float = 0.58,
        grasp_height: float = 0.44,
        lift_height: float = 0.70,
        place_position: Tuple[float, float, float] = (0.45, -0.55, 0.44),
        step_sleep: float = 0.0,
    ):
        """
        Initialize pick-and-place controller.
        
        Args:
            env: PyBullet environment
            camera: Wrist camera for perception
            detector: Object detector
            servoing_gain: Gain for visual servoing approach
            convergence_threshold: Pixel error for convergence
            max_servo_iterations: Max iterations for servo approach
            hover_height: Height to maintain during approach (meters)
            grasp_height: Height for grasping (meters above table)
            lift_height: Height to lift object to (meters)
            place_position: World coordinates for placing
            step_sleep: Seconds to sleep per stepSimulation tick (0 = max speed)
        """
        self.env = env
        self.camera = camera
        self.detector = detector
        self.hover_height = hover_height
        self.grasp_height = grasp_height
        self.lift_height = lift_height
        self.place_position = np.array(place_position)
        self.step_sleep = step_sleep
        
        # Sub-controllers
        self.kinematics = Kinematics(
            robot_id=env.robot_id,
            ee_link=env.EE_LINK,
        )
        self.gripper = PandaGripper(robot_id=env.robot_id)
        self.servo_controller = ServoingController(
            env=env,
            camera=camera,
            detector=detector,
            servoing_gain=servoing_gain,
            convergence_threshold=convergence_threshold,
            max_iterations=max_servo_iterations,
            target_height=hover_height,
        )
    
    def _move_to_position(
        self,
        target_pos: np.ndarray,
        steps: int = 200,
        orientation=None,
    ):
        """
        Move EE to target position with a smooth, motor-driven trajectory.

        Replaces the old resetJointState teleportation with proper PD motor
        control and joint-space smooth-step interpolation.

        Args:
            target_pos:  Target EE position [x, y, z]
            steps:       Total simulation ticks for the move
                         (mapped to n_waypoints × settle_steps_per_waypoint)
            orientation: EE orientation quaternion (default: pointing down)
        """
        if orientation is None:
            orientation = p.getQuaternionFromEuler([np.pi, 0, 0])

        # Current joint configuration
        q_start = np.array([
            p.getJointState(self.env.robot_id, i)[0] for i in range(7)
        ])

        # Single IK solve for target configuration
        q_target = self.kinematics.solve_ik(target_pos, orientation)

        # Decompose steps into waypoints × settle ticks
        n_waypoints  = max(10, steps // 10)
        settle_steps = max(4,  steps // n_waypoints)

        # Smooth-step (ease-in / ease-out): s(t) = t²(3 − 2t)
        for wp in range(1, n_waypoints + 1):
            t = wp / n_waypoints
            s = t * t * (3.0 - 2.0 * t)
            q_wp = q_start + s * (q_target - q_start)

            # Drive all 7 arm joints with position-control motors
            for i in range(7):
                p.setJointMotorControl2(
                    self.env.robot_id, i,
                    p.POSITION_CONTROL,
                    targetPosition=q_wp[i],
                    positionGain=0.5,
                    velocityGain=1.0,
                    force=500.0,
                    maxVelocity=2.0,
                )

            # Advance physics
            for _ in range(settle_steps):
                p.stepSimulation()
                if self.step_sleep:
                    time.sleep(self.step_sleep)
    
    def pick_and_place(
        self,
        target_object: str,
        object_id: int = None,
        verbose: bool = True,
    ) -> PickPlaceResult:
        """
        Execute full pick-and-place pipeline.
        
        Args:
            target_object: Name of object to pick
            object_id: PyBullet body ID (for constraint-based grasping)
            verbose: Print progress
            
        Returns:
            PickPlaceResult
        """
        start_time = time.time()
        state = PickPlaceState.DETECT
        grasp_success = False
        place_success = False
        
        if verbose:
            print(f"\n--- Pick-and-Place: {target_object} ---")
        
        # ============================================
        # STATE: DETECT — move to scan pose above pick table
        # ============================================
        state = PickPlaceState.DETECT
        if verbose:
            print(f"  [{state.value}] Moving to scan pose above pick table...")
        
        # Move EE above the pick table center so wrist camera can see objects
        scan_pos = np.array([0.5, 0.0, self.hover_height])
        self._move_to_position(scan_pos, steps=200)
        self.gripper.open(wait_steps=20)
        
        # ============================================
        # STATE: APPROACH (visual servoing)
        # ============================================
        state = PickPlaceState.APPROACH
        if verbose:
            print(f"  [{state.value}] Visual servoing to target...")
        
        servo_result = self.servo_controller.servo_to_object(
            target_object=target_object,
            object_id=object_id,
            verbose=verbose,
        )
        
        if not servo_result.success:
            if verbose:
                print(f"  FAILED: Could not approach object (err={servo_result.final_error:.1f}px)")
            return PickPlaceResult(
                success=False,
                object_name=target_object,
                final_state=PickPlaceState.FAILED,
                grasp_success=False,
                place_success=False,
                duration=time.time() - start_time,
                error_message="Approach failed",
            )
        
        # ============================================
        # STATE: DESCEND
        # ============================================
        state = PickPlaceState.DESCEND
        if verbose:
            print(f"  [{state.value}] Lowering to grasp height...")
        
        # Compute adaptive grasp height from object's actual Z position
        # Panda gripper finger tips are ~10cm below the EE link (link 11)
        FINGER_TIP_OFFSET = 0.10  # metres below EE link
        if object_id is not None:
            obj_pos, _ = p.getBasePositionAndOrientation(object_id)
            adaptive_grasp_z = obj_pos[2] + FINGER_TIP_OFFSET
            if verbose:
                print(f"    Object z={obj_pos[2]:.3f}m → EE grasp z={adaptive_grasp_z:.3f}m")
        else:
            adaptive_grasp_z = self.grasp_height
        
        ee_pos, _ = self.kinematics.get_ee_pose()
        descend_target = ee_pos.copy()
        descend_target[2] = adaptive_grasp_z
        
        # Descend gradually
        n_steps = 5
        for i in range(n_steps):
            frac = (i + 1) / n_steps
            intermediate = ee_pos + frac * (descend_target - ee_pos)
            self._move_to_position(intermediate, steps=100)
        
        # ============================================
        # STATE: GRASP
        # ============================================
        state = PickPlaceState.GRASP
        if verbose:
            print(f"  [{state.value}] Closing gripper...")
        
        if object_id is not None:
            self.gripper.grasp(object_id, wait_steps=50)
        else:
            self.gripper.close(wait_steps=50)
        grasp_success = self.gripper.is_grasping()
        
        if verbose:
            print(f"  Grasp {'✓ success' if grasp_success else '✗ failed'} "
                  f"(opening={self.gripper.get_opening():.4f}m)")
        
        # ============================================
        # STATE: LIFT
        # ============================================
        state = PickPlaceState.LIFT
        if verbose:
            print(f"  [{state.value}] Lifting object...")
        
        ee_pos, _ = self.kinematics.get_ee_pose()
        lift_target = ee_pos.copy()
        lift_target[2] = self.lift_height
        
        # Lift gradually
        for i in range(n_steps):
            frac = (i + 1) / n_steps
            intermediate = ee_pos + frac * (lift_target - ee_pos)
            self._move_to_position(intermediate, steps=100)
        
        # Check if still grasping after lift
        still_grasping = self.gripper.is_grasping()
        if verbose:
            print(f"  Still grasping after lift: {'✓' if still_grasping else '✗'}")
        
        # ============================================
        # STATE: MOVE (to place target)
        # ============================================
        state = PickPlaceState.MOVE
        if verbose:
            print(f"  [{state.value}] Moving to place target...")
        
        move_target = self.place_position.copy()
        move_target[2] = self.lift_height  # Keep at lift height during move
        
        # Move horizontally first (at lift height)
        self._move_to_position(move_target, steps=300)
        
        # ============================================
        # STATE: PLACE
        # ============================================
        state = PickPlaceState.PLACE
        if verbose:
            print(f"  [{state.value}] Placing object...")
        
        # Lower to place height
        place_target = self.place_position.copy()
        place_target[2] = self.grasp_height + 0.02  # Slightly above table
        
        ee_pos, _ = self.kinematics.get_ee_pose()
        for i in range(n_steps):
            frac = (i + 1) / n_steps
            intermediate = ee_pos + frac * (place_target - ee_pos)
            self._move_to_position(intermediate, steps=100)
        
        # Open gripper to release
        self.gripper.release(wait_steps=50)
        
        # Lift away
        retreat_pos = place_target.copy()
        retreat_pos[2] = self.lift_height
        self._move_to_position(retreat_pos, steps=200)
        
        place_success = grasp_success and still_grasping
        
        # ============================================
        # STATE: DONE
        # ============================================
        state = PickPlaceState.DONE
        duration = time.time() - start_time
        
        overall_success = place_success
        
        if verbose:
            print(f"  [{state.value}] {'✓ SUCCESS' if overall_success else '✗ FAILED'} "
                  f"({duration:.1f}s)")
        
        return PickPlaceResult(
            success=overall_success,
            object_name=target_object,
            final_state=state,
            grasp_success=grasp_success,
            place_success=place_success,
            duration=duration,
        )
