#!/usr/bin/env python3
"""Test script to analyze actual colors in simulation."""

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

    # Save image for inspection
    cv2.imwrite(f'/tmp/test_{obj_name}.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    # Find non-gray pixels (not robot/background)
    # Gray pixels have low saturation
    mask_colored = hsv[:, :, 1] > 50  # Saturation > 50

    if mask_colored.sum() > 0:
        colored_pixels = hsv[mask_colored]

        # Get statistics
        h_mean = colored_pixels[:, 0].mean()
        s_mean = colored_pixels[:, 1].mean()
        v_mean = colored_pixels[:, 2].mean()

        h_min = colored_pixels[:, 0].min()
        h_max = colored_pixels[:, 0].max()
        s_min = colored_pixels[:, 1].min()
        s_max = colored_pixels[:, 1].max()
        v_min = colored_pixels[:, 2].min()
        v_max = colored_pixels[:, 2].max()

        print(f"Colored pixels found: {mask_colored.sum()}")
        print(f"HSV Mean: H={h_mean:.1f}, S={s_mean:.1f}, V={v_mean:.1f}")
        print(f"HSV Range:")
        print(f"  H: [{h_min:.1f}, {h_max:.1f}]")
        print(f"  S: [{s_min:.1f}, {s_max:.1f}]")
        print(f"  V: [{v_min:.1f}, {v_max:.1f}]")

        # Suggest threshold
        print(f"\nSuggested threshold:")
        print(f"  'hsv_lower': np.array([{max(0, h_min-5):.0f}, {max(0, s_min-10):.0f}, {max(0, v_min-10):.0f}]),")
        print(f"  'hsv_upper': np.array([{min(179, h_max+5):.0f}, {min(255, s_max+10):.0f}, {min(255, v_max+10):.0f}]),")
    else:
        print("No colored pixels found!")

env.close()
print(f"\n{'='*60}")
print("Test complete! Images saved to /tmp/test_*.png")
