"""
Wrist-mounted camera for the Franka Panda robot.
"""

import pybullet as p
import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class CameraIntrinsics:
    """Camera intrinsic parameters."""
    fx: float  # Focal length x
    fy: float  # Focal length y
    cx: float  # Principal point x
    cy: float  # Principal point y
    width: int
    height: int
    
    @property
    def K(self) -> np.ndarray:
        """Get 3x3 intrinsic matrix."""
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ])


class WristCamera:
    """
    Wrist-mounted camera attached to Panda's end-effector.
    
    Provides RGB and depth image capture with camera pose tracking.
    """
    
    def __init__(
        self,
        robot_id: int,
        ee_link: int = 11,
        width: int = 640,
        height: int = 480,
        fov: float = 90.0,
        near: float = 0.01,
        far: float = 5.0,
        offset: Tuple[float, float, float] = (0.0, 0.0, 0.05),
    ):
        """
        Initialize wrist-mounted camera.
        
        Args:
            robot_id: PyBullet robot body ID
            ee_link: End-effector link index
            width: Image width in pixels
            height: Image height in pixels
            fov: Field of view in degrees
            near: Near clipping plane
            far: Far clipping plane
            offset: Camera offset from EE frame (x, y, z)
        """
        self.robot_id = robot_id
        self.ee_link = ee_link
        self.width = width
        self.height = height
        self.fov = fov
        self.near = near
        self.far = far
        self.offset = np.array(offset)
        
        # Auto-detect render mode: use OpenGL in GUI, TinyRenderer in headless
        connection_info = p.getConnectionInfo()
        self._renderer = (p.ER_BULLET_HARDWARE_OPENGL
                          if connection_info.get("isConnected") and
                             connection_info.get("connectionMethod") == p.GUI
                          else p.ER_TINY_RENDERER)
        
        # Compute intrinsics from FOV
        self.aspect = width / height
        fov_rad = np.radians(fov)
        self.fy = height / (2 * np.tan(fov_rad / 2))
        self.fx = self.fy  # Square pixels
        self.cx = width / 2
        self.cy = height / 2
        
        # Pre-compute projection matrix
        self.projection_matrix = p.computeProjectionMatrixFOV(
            fov=fov,
            aspect=self.aspect,
            nearVal=near,
            farVal=far
        )
    
    @property
    def intrinsics(self) -> CameraIntrinsics:
        """Get camera intrinsic parameters."""
        return CameraIntrinsics(
            fx=self.fx,
            fy=self.fy,
            cx=self.cx,
            cy=self.cy,
            width=self.width,
            height=self.height
        )
    
    def get_camera_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get current camera pose in world frame.
        
        Returns:
            Tuple of (position, rotation_matrix)
        """
        # Get end-effector state
        state = p.getLinkState(self.robot_id, self.ee_link)
        ee_pos = np.array(state[4])
        ee_orn = np.array(state[5])  # Quaternion
        
        # Convert quaternion to rotation matrix
        rot_matrix = np.array(p.getMatrixFromQuaternion(ee_orn)).reshape(3, 3)
        
        # Apply offset in EE frame
        cam_pos = ee_pos + rot_matrix @ self.offset
        
        return cam_pos, rot_matrix
    
    def _compute_view_matrix(self) -> np.ndarray:
        """Compute OpenGL view matrix for current camera pose."""
        cam_pos, rot_matrix = self.get_camera_pose()
        
        # Camera looks along +Z_local of the EE frame.
        # At Panda home pose, Z_local = [0, 0, -1] world (DOWN toward table).
        # This aligns with pixel_to_world() geometry.
        cam_forward = rot_matrix @ np.array([0, 0, 1])   # +Z_local
        cam_up = rot_matrix @ np.array([-1, 0, 0])        # -X_local as up
        
        target_pos = cam_pos + cam_forward
        
        view_matrix = p.computeViewMatrix(
            cameraEyePosition=cam_pos.tolist(),
            cameraTargetPosition=target_pos.tolist(),
            cameraUpVector=cam_up.tolist()
        )
        
        return view_matrix
    
    def capture(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Capture RGB and depth images.

        Returns:
            Tuple of (rgb_image, depth_image, segmentation_mask)
            - rgb_image: (H, W, 3) uint8 array
            - depth_image: (H, W) float32 array in meters
            - segmentation_mask: (H, W) int32 array of object IDs
        """
        view_matrix = self._compute_view_matrix()

        # Use TinyRenderer for headless compatibility
        # ER_BULLET_HARDWARE_OPENGL requires a display and hangs in headless mode
        _, _, rgb, depth_buffer, segmentation = p.getCameraImage(
            width=self.width,
            height=self.height,
            viewMatrix=view_matrix,
            projectionMatrix=self.projection_matrix,
            renderer=self._renderer
        )
        
        # Process RGB (remove alpha channel)
        rgb = np.array(rgb, dtype=np.uint8).reshape(self.height, self.width, 4)
        rgb = rgb[:, :, :3]  # Remove alpha
        
        # Convert depth buffer to meters
        # PyBullet depth buffer is normalized: depth = far * near / (far - (far - near) * buffer)
        depth_buffer = np.array(depth_buffer, dtype=np.float32).reshape(self.height, self.width)
        depth = self.far * self.near / (self.far - (self.far - self.near) * depth_buffer)
        
        # Segmentation mask
        segmentation = np.array(segmentation, dtype=np.int32).reshape(self.height, self.width)
        
        return rgb, depth, segmentation
    
    def capture_rgb(self) -> np.ndarray:
        """Capture only RGB image."""
        rgb, _, _ = self.capture()
        return rgb
    
    def capture_depth(self) -> np.ndarray:
        """Capture only depth image."""
        _, depth, _ = self.capture()
        return depth
    
    def pixel_to_camera_frame(
        self,
        u: float,
        v: float,
        depth: float
    ) -> np.ndarray:
        """
        Convert pixel coordinates to 3D point in camera frame.
        
        Args:
            u: Pixel x coordinate
            v: Pixel y coordinate
            depth: Depth value in meters
            
        Returns:
            3D point [x, y, z] in camera frame
        """
        x = (u - self.cx) * depth / self.fx
        y = (v - self.cy) * depth / self.fy
        z = depth
        return np.array([x, y, z])
    
    def pixel_to_world(
        self,
        u: float,
        v: float,
        depth: float
    ) -> np.ndarray:
        """
        Convert pixel coordinates to 3D point in world frame.
        
        Args:
            u: Pixel x coordinate
            v: Pixel y coordinate
            depth: Depth value in meters
            
        Returns:
            3D point [x, y, z] in world frame
        """
        # Get point in camera frame
        point_cam = self.pixel_to_camera_frame(u, v, depth)
        
        # Transform to world frame
        cam_pos, rot_matrix = self.get_camera_pose()
        point_world = cam_pos + rot_matrix @ point_cam
        
        return point_world


