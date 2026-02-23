#!/usr/bin/env python3
"""Debug script to check camera projection and object visibility."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pybullet as p
from visiontouch.simulation.environment import PandaEnvironment
from visiontouch.simulation.camera import WristCamera
from visiontouch.simulation.objects import YCBObjectLoader

# Initialize
env = PandaEnvironment(gui=False)
camera = WristCamera(robot_id=env.robot_id, ee_link=env.EE_LINK)
object_loader = YCBObjectLoader()

# Spawn object
env.reset()
obj_id = object_loader.load_object('mustard_bottle')

# Let settle
for _ in range(100):
    env.step()

# Get camera pose
cam_pos, cam_rot = camera.get_camera_pose()
print(f"Camera position: {cam_pos}")
print(f"Camera rotation shape: {cam_rot.shape}")

# Get object position
obj_pos, obj_orn = p.getBasePositionAndOrientation(obj_id)
obj_pos = np.array(obj_pos)
print(f"\nObject position: {obj_pos}")

# Transform to camera frame
obj_in_world = obj_pos - cam_pos
print(f"Object relative to camera (world): {obj_in_world}")

obj_in_cam = cam_rot.T @ obj_in_world
print(f"Object in camera frame: {obj_in_cam}")
print(f"  (Positive Z = in front of camera)")

# Check if visible
if obj_in_cam[2] > 0:
    print("\n✓ Object is in front of camera")

    # Project
    fx, fy = camera.fx, camera.fy
    cx, cy = camera.cx, camera.cy

    x_img = fx * (-obj_in_cam[0] / obj_in_cam[2]) + cx
    y_img = fy * (-obj_in_cam[1] / obj_in_cam[2]) + cy

    print(f"Projected pixel coordinates: ({x_img:.1f}, {y_img:.1f})")
    print(f"Image size: {camera.width} x {camera.height}")

    if 0 <= x_img < camera.width and 0 <= y_img < camera.height:
        print("✓ Object is visible in image!")
    else:
        print("✗ Object is outside image bounds")
else:
    print("\n✗ Object is behind camera")

# Get EE pose
ee_pos, ee_orn = env.get_ee_pose()
print(f"\nEnd-effector position: {ee_pos}")

env.close()
