"""
PyBullet simulation environment with Franka Emika Panda robot.

Two-table layout:
  Table 1 (pick)  — long axis along Y, in front of the robot
  Table 2 (place) — long axis along X, perpendicular to Table 1, to the right

Physics settings:
  - 240 Hz physics, 4 sub-steps  → stable contact dynamics
  - 20 solver iterations          → accurate constraint resolution
  - Proper friction on tables and ground
"""

import pybullet as p
import pybullet_data
import numpy as np
from typing import Optional, Tuple, List


# Shared table surface height (metres) — referenced by objects.py and pick_place.py
TABLE_HEIGHT = 0.4

# Physics frequency
PHYSICS_HZ = 240
PHYSICS_TIMESTEP = 1.0 / PHYSICS_HZ


class PandaEnvironment:
    """
    PyBullet environment with Franka Panda robot.

    Provides interface for robot control and simulation stepping.
    """

    # Panda joint indices (7 DOF arm + 2 finger joints)
    ARM_JOINTS   = list(range(7))
    FINGER_JOINTS = [9, 10]
    EE_LINK = 11  # End-effector link index

    # Panda joint names (for ROS joint_states messages)
    ARM_JOINT_NAMES = [
        "panda_joint1", "panda_joint2", "panda_joint3",
        "panda_joint4", "panda_joint5", "panda_joint6", "panda_joint7",
    ]
    FINGER_JOINT_NAMES = ["panda_finger_joint1", "panda_finger_joint2"]

    # ── Table geometry (half-extents) ──────────────────────────────────────────
    # Pick table:  0.4 m (X) × 0.6 m (Y) × 0.4 m (Z), centred at (0.5,  0)
    PICK_TABLE_CENTER  = [0.5,   0.0,  TABLE_HEIGHT / 2]
    PICK_TABLE_EXTENTS = [0.2,   0.3,  TABLE_HEIGHT / 2]

    # Place table: 0.5 m (X) × 0.3 m (Y) × 0.4 m (Z), centred at (0.45, -0.55)
    # Long axis along X  →  perpendicular to pick table (long axis along Y)
    PLACE_TABLE_CENTER  = [0.45, -0.55, TABLE_HEIGHT / 2]
    PLACE_TABLE_EXTENTS = [0.25,  0.15, TABLE_HEIGHT / 2]

    def __init__(
        self,
        gui: bool = True,
        timestep: float = PHYSICS_TIMESTEP,
        gravity: float = -9.81,
    ):
        """
        Initialize the PyBullet environment.

        Args:
            gui:       Whether to use GUI mode
            timestep:  Physics timestep (default 1/240 s)
            gravity:   Gravity value (negative = downward)
        """
        self.gui = gui
        self.timestep = timestep
        self.gravity = gravity

        self.physics_client  = None
        self.robot_id        = None
        self.plane_id        = None
        self.pick_table_id   = None
        self.place_table_id  = None

        self._setup_simulation()

    # ──────────────────────────────────────────────────────────────────────────
    def _setup_simulation(self) -> None:
        """Initialize PyBullet simulation with proper physics settings."""
        if self.gui:
            self.physics_client = p.connect(p.GUI)
            # Wide view showing both tables
            p.resetDebugVisualizerCamera(
                cameraDistance=2.0,
                cameraYaw=30,
                cameraPitch=-35,
                cameraTargetPosition=[0.4, -0.2, 0.2],
            )
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS,             0)
            p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW,  0)
            p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW,0)
            p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0)
        else:
            self.physics_client = p.connect(p.DIRECT)

        # ── Physics engine parameters ──────────────────────────────────────
        p.setTimeStep(self.timestep)
        p.setGravity(0, 0, self.gravity)
        p.setPhysicsEngineParameter(
            fixedTimeStep=self.timestep,
            numSolverIterations=20,       # default is 5; more → stable contacts
            numSubSteps=4,                # sub-step for CCD / tunnelling
            enableConeFriction=1,
            contactBreakingThreshold=0.001,
            erp=0.2,                      # error reduction (Baumgarte)
            contactERP=0.2,
        )
        p.configureDebugVisualizer(p.COV_ENABLE_PLANAR_REFLECTION, 0)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        # Ground plane — set friction so objects don't slide if they fall off
        self.plane_id = p.loadURDF("plane.urdf")
        p.changeDynamics(
            self.plane_id, -1,
            lateralFriction=0.6,
            restitution=0.05,
        )

        # Two physical tables
        self._setup_tables()

        # Franka Panda
        self.robot_id = p.loadURDF(
            "franka_panda/panda.urdf",
            basePosition=[0, 0, 0],
            baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
            useFixedBase=True,
        )

        # Joint info cache
        self.num_joints = p.getNumJoints(self.robot_id)
        self.joint_info = {}
        for i in range(self.num_joints):
            info = p.getJointInfo(self.robot_id, i)
            self.joint_info[i] = {
                "name":        info[1].decode("utf-8"),
                "type":        info[2],
                "lower_limit": info[8],
                "upper_limit": info[9],
                "max_force":   info[10],
                "max_velocity":info[11],
            }

        # Force/torque sensors on arm
        for joint in self.ARM_JOINTS:
            p.enableJointForceTorqueSensor(self.robot_id, joint, enableSensor=True)

        self.reset()

    # ──────────────────────────────────────────────────────────────────────────
    def _setup_tables(self) -> None:
        """
        Create two static table bodies.

        Table 1 (pick)  — long axis Y, directly in front of robot
        Table 2 (place) — long axis X, to the right, perpendicular
        Both surfaces sit at z = TABLE_HEIGHT.
        """
        def _make_table(center, half_extents, color):
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
            vis = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=half_extents,
                rgbaColor=color,
                specularColor=[0.05, 0.05, 0.05],
            )
            body_id = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis,
                basePosition=center,
            )
            # Proper table surface physics
            p.changeDynamics(
                body_id, -1,
                lateralFriction=0.8,
                rollingFriction=0.001,
                spinningFriction=0.001,
                restitution=0.05,
                contactStiffness=1e6,
                contactDamping=1e4,
            )
            return body_id

        # Warm oak — pick table
        self.pick_table_id = _make_table(
            self.PICK_TABLE_CENTER,
            self.PICK_TABLE_EXTENTS,
            color=[0.76, 0.60, 0.42, 1.0],
        )
        # Dark walnut — place table
        self.place_table_id = _make_table(
            self.PLACE_TABLE_CENTER,
            self.PLACE_TABLE_EXTENTS,
            color=[0.55, 0.37, 0.20, 1.0],
        )

    # ──────────────────────────────────────────────────────────────────────────
    def reset(self, joint_positions: Optional[List[float]] = None) -> np.ndarray:
        """Reset robot to home position."""
        if joint_positions is None:
            joint_positions = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]

        for i, pos in enumerate(joint_positions):
            p.resetJointState(self.robot_id, self.ARM_JOINTS[i], pos)

        # Open gripper
        for finger in self.FINGER_JOINTS:
            p.resetJointState(self.robot_id, finger, 0.04)

        # Settle
        for _ in range(240):          # 1 second at 240 Hz
            p.stepSimulation()

        return self.get_joint_positions()

    # ──────────────────────────────────────────────────────────────────────────
    def get_joint_positions(self) -> np.ndarray:
        """Get current arm joint positions (7,)."""
        return np.array([p.getJointState(self.robot_id, j)[0]
                         for j in self.ARM_JOINTS])

    def get_joint_velocities(self) -> np.ndarray:
        """Get current arm joint velocities (7,)."""
        return np.array([p.getJointState(self.robot_id, j)[1]
                         for j in self.ARM_JOINTS])

    def get_finger_positions(self) -> np.ndarray:
        """Get current finger joint positions (2,)."""
        return np.array([p.getJointState(self.robot_id, j)[0]
                         for j in self.FINGER_JOINTS])

    def get_ee_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (position [x,y,z], orientation quaternion [x,y,z,w])."""
        state = p.getLinkState(self.robot_id, self.EE_LINK)
        return np.array(state[4]), np.array(state[5])

    # ──────────────────────────────────────────────────────────────────────────
    def set_joint_positions(
        self,
        positions: np.ndarray,
        max_velocity: float = 2.0,
        force: float = 500.0,
    ) -> None:
        """
        Drive arm joints with position-control motors.

        Args:
            positions:    Target joint positions (7,)
            max_velocity: Maximum joint velocity (rad/s)
            force:        Maximum motor force (N·m)
        """
        for i, pos in enumerate(positions):
            p.setJointMotorControl2(
                self.robot_id,
                self.ARM_JOINTS[i],
                p.POSITION_CONTROL,
                targetPosition=pos,
                maxVelocity=max_velocity,
                force=force,
                positionGain=0.3,
                velocityGain=1.0,
            )

    def move_to_pose(
        self,
        position: np.ndarray,
        orientation: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """IK-based move — returns joint solution (does not step simulation)."""
        if orientation is None:
            orientation = p.getQuaternionFromEuler([np.pi, 0, 0])
        joint_positions = p.calculateInverseKinematics(
            self.robot_id, self.EE_LINK, position, orientation,
            maxNumIterations=200, residualThreshold=1e-6,
        )
        return np.array(joint_positions[:7])

    def step(self, n_steps: int = 1) -> None:
        """Advance physics by n_steps ticks."""
        for _ in range(n_steps):
            p.stepSimulation()

    # ──────────────────────────────────────────────────────────────────────────
    def close(self) -> None:
        """Disconnect physics server."""
        if self.physics_client is not None:
            p.disconnect()
            self.physics_client = None

    def __del__(self):
        self.close()
