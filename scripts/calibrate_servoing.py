#!/usr/bin/env python3
"""
Calibrate VisionTouch servoing frame using IK.

Moves robot in +X and +Y directions (World Frame) and measures image displacement
to determine servoing signs. Matches controller implementation.
"""

import sys
from pathlib import Path
import numpy as np
import time
import pybullet as p

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from visiontouch.simulation.environment import PandaEnvironment
from visiontouch.simulation.camera import WristCamera
from visiontouch.simulation.objects import YCBObjectLoader
from visiontouch.perception.sam_detector import SAMObjectDetector

def calibrate():
    print("Initializing simulation...")
    # Use GUI=False for speed, but ensure camera rendering works
    env = PandaEnvironment(gui=False)
    camera = WristCamera(
        robot_id=env.robot_id,
        ee_link=env.EE_LINK,
        width=640,
        height=480,
    )
    object_loader = YCBObjectLoader()
    
    print("Loading SAM detector...")
    detector = SAMObjectDetector(checkpoint_path="models/sam_vit_b.pth")
    
    # Reset to look down
    init_pose = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
    env.reset(init_pose)
    
    # Load object at expected center
    # Robot is at (0,0), looking forward +X.
    # Camera at init_pose looks down at approx (0.5, 0).
    object_loader.remove_all_objects()
    target_pos = [0.5, 0.0, 0.05]
    object_loader.load_object("mustard_bottle", position=target_pos)
    
    # Settle
    for _ in range(50):
        env.step()
        
    print("\n--- BASELINE ---")
    rgb, depth, seg = camera.capture()
    det0 = detector.detect(rgb)
    if not det0:
        print("Failed to detect object at baseline!")
        return
    print(f"Baseline object at: ({det0.pixel_x}, {det0.pixel_y})")
    u0, v0 = det0.pixel_x, det0.pixel_y
    
    # ---------------------------------------------------------
    # Move +X (Forward in World Frame)
    # ---------------------------------------------------------
    print("\n--- MOVING +X (0.1m) ---")
    ee_pos, ee_orn = env.get_ee_pose()
    print(f"Start EE: {ee_pos}")
    target_pos = ee_pos + np.array([0.1, 0.0, 0.0]) # +X World
    
    joint_target = env.move_to_pose(target_pos, ee_orn)
    env.set_joint_positions(joint_target)
    for _ in range(100): env.step()
    
    ee_pos_new, _ = env.get_ee_pose()
    print(f"End EE: {ee_pos_new}")
    
    # Analyze image
    rgb, depth, seg = camera.capture()
    det_x = detector.detect(rgb)
    if not det_x:
        print("Failed to detect object after X motion!")
    else:
        u_x, v_x = det_x.pixel_x, det_x.pixel_y
        du = u_x - u0
        dv = v_x - v0
        print(f"After +X motion: ({u_x}, {v_x})")
        print(f"Displacement (Delta): du={du}, dv={dv}")
        
        # Interpretation
        if abs(du) > abs(dv):
            print("=> +X motion affects u (Horizontal) primarily.")
        else:
            print("=> +X motion affects v (Vertical) primarily.")
            
        if dv < 0:
            print("=> +X motion moves object UP in image (-v).")
            # If +X -> -v (UP).
            # If Object is UP (error_y > 0), we want to move it DOWN (+v).
            # So we need -X (moves it DOWN +v).
            # vx = -gain * error_y.
        else:
            print("=> +X motion moves object DOWN in image (+v).")
            # If +X -> +v (DOWN).
            # If Object is UP (error_y > 0), we want to move it DOWN (+v).
            # So we need +X motion.
            # vx = +gain * error_y.

    # ---------------------------------------------------------
    # Reset
    # ---------------------------------------------------------
    env.reset(init_pose)
    object_loader.remove_all_objects()
    object_loader.load_object("mustard_bottle", position=[0.5, 0.0, 0.05])
    for _ in range(50): env.step()
    
    # ---------------------------------------------------------
    # Move +Y (Left in World Frame)
    # ---------------------------------------------------------
    print("\n--- MOVING +Y (0.05m) ---")
    ee_pos, ee_orn = env.get_ee_pose()
    target_pos = ee_pos + np.array([0.0, 0.05, 0.0]) # +Y World
    
    joint_target = env.move_to_pose(target_pos, ee_orn)
    env.set_joint_positions(joint_target)
    for _ in range(50): env.step()
        
    rgb, depth, seg = camera.capture()
    det_y = detector.detect(rgb)
    if not det_y:
        print("Failed to detect object after Y motion!")
    else:
        u_y, v_y = det_y.pixel_x, det_y.pixel_y
        du = u_y - u0
        dv = v_y - v0
        print(f"After +Y motion: ({u_y}, {v_y})")
        print(f"Displacement (Delta): du={du}, dv={dv}")
        
        if abs(du) > abs(dv):
            print("=> +Y motion affects u (Horizontal) primarily.")
            if du < 0:
                print("=> +Y motion moves object LEFT in image (-u).")
                # If +Y -> -u.
                # If Object is RIGHT (error_x < 0).
                # We want to move it LEFT (-u).
                # So we need +Y motion.
                # vy = -gain * error_x (since error_x is negative).
            else:
                print("=> +Y motion moves object RIGHT in image (+u).")
                # If +Y -> +u.
                # If Object is LEFT (error_x > 0).
                # We want to move it RIGHT (+u).
                # So we need +Y motion.
                # vy = +gain * error_x.
        else:
            print("=> +Y motion affects v (Vertical) primarily.")

    env.close()

if __name__ == "__main__":
    calibrate()
