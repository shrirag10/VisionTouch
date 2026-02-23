#!/usr/bin/env python3
"""Test script to analyze ALL colors in simulation (including low saturation)."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import cv2
from visiontouch.simulation.environment import PandaEnvironment
from visiontouch.simulation.camera import WristCamera
from visiontouch.simulation.objects import YCBObjectLoader

# Initialize simulation
env = PandaEnvironment(gui=False)
camera = WristCamera(
    robot_id=env.robot_id,
    ee_link=env.EE_LINK,
    width=640,
    height=480,
)
object_loader = YCBObjectLoader()

# Test each object
for obj_name in object_loader.object_names:
    print(f"\n{'='*60}")
    print(f"Testing: {obj_name}")
    print('='*60)

    # Spawn object
    object_loader.remove_all_objects()
    env.reset()
    obj_id = object_loader.load_object(obj_name)

    # Let settle
    for _ in range(100):
        env.step()

    # Capture image
    rgb, _, _ = camera.capture()
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    # Get object definition for expected color
    obj_def = object_loader.OBJECT_DEFINITIONS[obj_name]
    expected_color = obj_def['color']
    print(f"Expected RGBA: {expected_color}")

    # Analyze center region where object should be
    h, w = rgb.shape[:2]
    center_region = rgb[h//3:2*h//3, w//3:2*w//3]
    center_hsv = hsv[h//3:2*h//3, w//3:2*w//3]

    # Get RGB stats
    rgb_mean = center_region.reshape(-1, 3).mean(axis=0)
    print(f"Center region RGB mean: {rgb_mean}")

    # Get HSV stats
    hsv_mean = center_hsv.reshape(-1, 3).mean(axis=0)
    hsv_pixels = center_hsv.reshape(-1, 3)
    h_vals = hsv_pixels[:, 0]
    s_vals = hsv_pixels[:, 1]
    v_vals = hsv_pixels[:, 2]

    print(f"Center region HSV mean: H={hsv_mean[0]:.1f}, S={hsv_mean[1]:.1f}, V={hsv_mean[2]:.1f}")
    print(f"HSV ranges in center:")
    print(f"  H: [{h_vals.min():.1f}, {h_vals.max():.1f}]")
    print(f"  S: [{s_vals.min():.1f}, {s_vals.max():.1f}]")
    print(f"  V: [{v_vals.min():.1f}, {v_vals.max():.1f}]")

env.close()
print(f"\n{'='*60}")
print("Analysis complete!")
