"""
Kinematics utilities for robot control.
"""

import pybullet as p
import numpy as np
from typing import Tuple, Optional


class Kinematics:
    """
    Kinematics utilities for Franka Panda robot.
    
    Provides IK solving and coordinate transformations.
    """
    
    def __init__(
        self,
        robot_id: int,
        ee_link: int = 11,
        arm_joints: list = None,
    ):
        """
        Initialize kinematics helper.
        
        Args:
            robot_id: PyBullet body ID of robot
            ee_link: End-effector link index
            arm_joints: List of arm joint indices
        """
        self.robot_id = robot_id
        self.ee_link = ee_link
        self.arm_joints = arm_joints or list(range(7))
        
        # Get joint limits
        self.joint_limits = []
        for joint in self.arm_joints:
            info = p.getJointInfo(robot_id, joint)
            self.joint_limits.append({
                'lower': info[8],
                'upper': info[9],
            })
    
    def get_ee_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get current end-effector pose.
        
        Returns:
            Tuple of (position [x,y,z], orientation [x,y,z,w])
        """
        state = p.getLinkState(self.robot_id, self.ee_link)
        position = np.array(state[4])
        orientation = np.array(state[5])
        return position, orientation
    
    def solve_ik(
        self,
        target_position: np.ndarray,
        target_orientation: Optional[np.ndarray] = None,
        current_joints: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Solve inverse kinematics for target pose.
        
        Args:
            target_position: Target position [x, y, z]
            target_orientation: Target orientation quaternion (optional)
            current_joints: Current joint positions (unused, for API compat)
            
        Returns:
            Joint positions (7,)
        """
        if target_orientation is None:
            # Default: pointing down
            target_orientation = p.getQuaternionFromEuler([np.pi, 0, 0])
        
        # Solve IK - PyBullet uses current robot state as starting point
        joint_positions = p.calculateInverseKinematics(
            bodyUniqueId=self.robot_id,
            endEffectorLinkIndex=self.ee_link,
            targetPosition=target_position.tolist(),
            targetOrientation=target_orientation if isinstance(target_orientation, (list, tuple)) else target_orientation.tolist(),
            maxNumIterations=100,
            residualThreshold=1e-5,
        )
        
        # Only return arm joints (first 7)
        return np.array(joint_positions[:7])
    
    def compute_jacobian(self, joint_positions: np.ndarray) -> np.ndarray:
        """
        Compute the Jacobian matrix at given configuration.
        
        Args:
            joint_positions: Joint positions (7,)
            
        Returns:
            Jacobian matrix (6, 7) for [linear; angular] velocities
        """
        # Zero velocities and accelerations for Jacobian computation
        zero_vec = [0.0] * 7
        
        linear_jac, angular_jac = p.calculateJacobian(
            self.robot_id,
            self.ee_link,
            localPosition=[0, 0, 0],
            objPositions=joint_positions.tolist(),
            objVelocities=zero_vec,
            objAccelerations=zero_vec
        )
        
        # Stack into 6x7 matrix
        J = np.vstack([
            np.array(linear_jac),
            np.array(angular_jac)
        ])
        
        return J
    
    def forward_kinematics(
        self,
        joint_positions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute forward kinematics.
        
        Args:
            joint_positions: Joint positions (7,)
            
        Returns:
            Tuple of (position, orientation)
        """
        # Set joint positions temporarily
        current_positions = []
        for i, joint in enumerate(self.arm_joints):
            state = p.getJointState(self.robot_id, joint)
            current_positions.append(state[0])
            p.resetJointState(self.robot_id, joint, joint_positions[i])
        
        # Get EE pose
        position, orientation = self.get_ee_pose()
        
        # Restore original positions
        for i, joint in enumerate(self.arm_joints):
            p.resetJointState(self.robot_id, joint, current_positions[i])
        
        return position, orientation
    
    @staticmethod
    def quaternion_to_euler(quat: np.ndarray) -> np.ndarray:
        """Convert quaternion to Euler angles."""
        return np.array(p.getEulerFromQuaternion(quat))
    
    @staticmethod
    def euler_to_quaternion(euler: np.ndarray) -> np.ndarray:
        """Convert Euler angles to quaternion."""
        return np.array(p.getQuaternionFromEuler(euler))
