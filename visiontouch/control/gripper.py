"""
Gripper control for the Franka Panda robot.

Uses constraint-based grasping for reliable pick-and-place
in PyBullet simulation.
"""

import pybullet as p
import numpy as np


class PandaGripper:
    """
    Controls the Panda robot's parallel-jaw gripper.
    
    The Panda has two finger joints (indices 9 and 10).
    Max opening: 0.04m per finger (0.08m total).
    
    Uses PyBullet createConstraint for reliable grasping,
    since friction-only grasping is unreliable with primitive shapes.
    """
    
    FINGER_JOINTS = [9, 10]
    MAX_OPENING = 0.04
    CLOSED = 0.0
    OPEN = 0.04
    
    def __init__(self, robot_id: int, ee_link: int = 11, force: float = 40.0):
        """
        Initialize gripper controller.
        
        Args:
            robot_id: PyBullet robot body ID
            ee_link: End-effector link index
            force: Gripping force in Newtons
        """
        self.robot_id = robot_id
        self.ee_link = ee_link
        self.force = force
        self._grasp_constraint = None
        self._grasped_object = None
    
    def open(self, wait_steps: int = 50):
        """Open the gripper and release any grasped object."""
        # Remove constraint if grasping
        if self._grasp_constraint is not None:
            try:
                p.removeConstraint(self._grasp_constraint)
            except:
                pass
            self._grasp_constraint = None
            self._grasped_object = None
        
        for finger in self.FINGER_JOINTS:
            p.setJointMotorControl2(
                self.robot_id, finger,
                p.POSITION_CONTROL,
                targetPosition=self.OPEN,
                force=self.force,
            )
        for _ in range(wait_steps):
            p.stepSimulation()
    
    def close(self, wait_steps: int = 50):
        """Close the gripper."""
        for finger in self.FINGER_JOINTS:
            p.setJointMotorControl2(
                self.robot_id, finger,
                p.POSITION_CONTROL,
                targetPosition=self.CLOSED,
                force=self.force,
            )
        for _ in range(wait_steps):
            p.stepSimulation()
    
    def grasp(self, object_id: int, wait_steps: int = 50):
        """
        Grasp a specific object by closing gripper and creating a constraint.
        
        This is the reliable way to grasp in PyBullet — the constraint
        holds the object to the EE link regardless of friction limitations.
        
        Args:
            object_id: PyBullet body ID of object to grasp
            wait_steps: Simulation steps for gripper motor
        
        Returns:
            True if grasp constraint was created (object within reach)
        """
        # Close fingers
        self.close(wait_steps=wait_steps)
        
        # Get EE and object positions
        ee_state = p.getLinkState(self.robot_id, self.ee_link)
        ee_pos = np.array(ee_state[4])
        ee_orn = ee_state[5]
        
        obj_pos, obj_orn = p.getBasePositionAndOrientation(object_id)
        obj_pos = np.array(obj_pos)
        
        # Proximity check — only grasp if EE is close to the object
        distance = np.linalg.norm(ee_pos[:2] - obj_pos[:2])  # XY distance
        if distance > 0.25:
            print(f"  [gripper] Object too far (dist={distance:.3f}m > 0.25m) — skipping constraint")
            return False
        
        # Compute relative offset in EE frame
        ee_rot = np.array(p.getMatrixFromQuaternion(ee_orn)).reshape(3, 3)
        relative_pos = ee_rot.T @ (obj_pos - ee_pos)
        
        # Create fixed constraint
        self._grasp_constraint = p.createConstraint(
            parentBodyUniqueId=self.robot_id,
            parentLinkIndex=self.ee_link,
            childBodyUniqueId=object_id,
            childLinkIndex=-1,
            jointType=p.JOINT_FIXED,
            jointAxis=[0, 0, 0],
            parentFramePosition=relative_pos.tolist(),
            childFramePosition=[0, 0, 0],
        )
        self._grasped_object = object_id
        
        # Step to apply constraint
        for _ in range(10):
            p.stepSimulation()
    
    def release(self, wait_steps: int = 50):
        """Release the grasped object and open gripper."""
        self.open(wait_steps=wait_steps)
    
    def get_opening(self) -> float:
        """Get current gripper opening (sum of both fingers)."""
        total = 0.0
        for finger in self.FINGER_JOINTS:
            state = p.getJointState(self.robot_id, finger)
            total += state[0]
        return total
    
    def is_grasping(self) -> bool:
        """Check if gripper currently has a constraint (holding an object)."""
        return self._grasp_constraint is not None
    
    @property
    def grasped_object(self):
        """Get the ID of the currently grasped object."""
        return self._grasped_object
