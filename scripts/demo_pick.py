#!/usr/bin/env python3
"""
VisionTouch Complete Pick Demo - Full visual servoing + grasping sequence.

Demonstrates the complete pipeline:
1. Visual detection
2. Visual servoing to hover above object
3. Approach and grasp
4. Lift object
5. Move to drop location
"""

import argparse
import sys
import time
import numpy as np
from pathlib import Path
import pybullet as p

sys.path.insert(0, str(Path(__file__).parent.parent))

from visiontouch.simulation.environment import PandaEnvironment
from visiontouch.simulation.camera import WristCamera
from visiontouch.simulation.objects import YCBObjectLoader
from visiontouch.perception.sim_detector import SimulationDetector
from visiontouch.control.controller import ServoingController
from visiontouch.utils.visualization import Visualizer


def close_gripper(env, target_width=0.0):
    """Close gripper to grasp object."""
    for finger in env.FINGER_JOINTS:
        p.setJointMotorControl2(
            env.robot_id, finger,
            p.POSITION_CONTROL,
            targetPosition=target_width,
            force=100
        )


def open_gripper(env, target_width=0.04):
    """Open gripper to release object."""
    for finger in env.FINGER_JOINTS:
        p.setJointMotorControl2(
            env.robot_id, finger,
            p.POSITION_CONTROL,
            targetPosition=target_width,
            force=20
        )


def run_complete_pick_demo(target_object: str = None, record: bool = True):
    """Run complete pick and place demo."""

    print("=" * 70)
    print(" VisionTouch: Complete Pick & Place Demo".center(70))
    print("=" * 70)
    print()

    # Initialize
    env = PandaEnvironment(gui=True)
    camera = WristCamera(robot_id=env.robot_id, ee_link=env.EE_LINK, width=640, height=480)
    object_loader = YCBObjectLoader()
    detector = SimulationDetector(object_loader, camera)
    controller = ServoingController(
        env=env, camera=camera, detector=detector,
        servoing_gain=0.5, convergence_threshold=15.0,
        max_iterations=150, target_height=0.25
    )
    visualizer = Visualizer(output_dir="videos")

    # Select object
    if target_object is None:
        target_object = 'banana'

    print(f"Target object: {target_object}\n")

    # Start recording
    if record:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        video_name = f"pick_demo_{target_object}_{timestamp}.mp4"
        visualizer.start_recording(video_name, camera.width, camera.height)
        print(f"Recording to: videos/{video_name}\n")

    # Spawn object - try until visible
    env.reset()
    open_gripper(env)

    for attempt in range(10):
        object_loader.remove_all_objects()
        obj_id = object_loader.load_object(target_object)

        for _ in range(100):
            env.step()

        rgb, _, _ = camera.capture()
        detection = detector.detect(rgb, camera.width, camera.height)

        if detection.class_name != 'none':
            print(f"✓ Object spawned and visible at ({detection.pixel_x}, {detection.pixel_y})")
            break

    if detection.class_name == 'none':
        print("✗ Could not spawn object in view")
        env.close()
        return

    # ===== PHASE 1: Visual Servoing =====
    print("\n" + "=" * 70)
    print(" PHASE 1: Visual Servoing to Object".center(70))
    print("=" * 70)

    servoing = controller.servoing
    servoing.reset()

    converged = False
    for iteration in range(servoing.max_iterations):
        rgb, _, _ = camera.capture()
        detection = detector.detect(rgb, camera.width, camera.height)

        frame = visualizer.draw_detection(
            rgb, detection.pixel_x, detection.pixel_y,
            detection.class_name, detection.confidence
        )

        error_x, error_y, error_norm = servoing.compute_error(
            detection.pixel_x, detection.pixel_y
        )

        frame = visualizer.draw_servoing_state(
            frame, error_x, error_y, error_norm, iteration
        )

        if record:
            visualizer.add_frame(frame)

        if iteration % 10 == 0:
            print(f"  Iter {iteration:3d}: error={error_norm:6.1f}px, pos=({detection.pixel_x}, {detection.pixel_y})")

        if servoing.is_converged(error_norm):
            print(f"  ✓ Converged at iteration {iteration}!")
            converged = True
            break

        velocity, _ = servoing.compute_simple_velocity(detection.pixel_x, detection.pixel_y)
        ee_pos, ee_orn = controller.kinematics.get_ee_pose()
        new_pos = ee_pos + velocity * 0.1
        new_pos[2] = max(new_pos[2], 0.25)

        current_joints = env.get_joint_positions()
        target_joints = controller.kinematics.solve_ik(new_pos, ee_orn, current_joints)
        env.set_joint_positions(target_joints)
        env.step(n_steps=50)

    if not converged:
        print("  ✗ Did not converge, continuing anyway...")

    # ===== PHASE 2: Approach Object =====
    print("\n" + "=" * 70)
    print(" PHASE 2: Descending to Grasp Height".center(70))
    print("=" * 70)

    ee_pos, ee_orn = controller.kinematics.get_ee_pose()
    obj_pos, _ = p.getBasePositionAndOrientation(obj_id)

    print(f"  Current EE height: {ee_pos[2]:.3f}m")
    print(f"  Object height: {obj_pos[2]:.3f}m")
    print(f"  Target grasp height: {obj_pos[2] + 0.10:.3f}m")

    # Descend to grasp height
    grasp_height = obj_pos[2] + 0.10
    for step in range(30):
        t = step / 30.0
        ee_pos, ee_orn = controller.kinematics.get_ee_pose()
        target_pos = ee_pos.copy()
        target_pos[2] = ee_pos[2] * (1 - t) + grasp_height * t

        current_joints = env.get_joint_positions()
        target_joints = controller.kinematics.solve_ik(target_pos, ee_orn, current_joints)
        env.set_joint_positions(target_joints)
        env.step(n_steps=10)

        if record and step % 3 == 0:
            rgb, _, _ = camera.capture()
            frame = visualizer.draw_detection(rgb, 320, 240, f"Descending ({step}/30)", 1.0)
            visualizer.add_frame(frame)

    print(f"  ✓ Reached grasp height")

    # ===== PHASE 3: Close Gripper =====
    print("\n" + "=" * 70)
    print(" PHASE 3: Grasping Object".center(70))
    print("=" * 70)

    print("  Closing gripper...")
    for step in range(30):
        close_gripper(env, target_width=0.0)
        env.step(n_steps=5)

        if record and step % 3 == 0:
            rgb, _, _ = camera.capture()
            frame = visualizer.draw_detection(rgb, 320, 240, f"Grasping ({step}/30)", 1.0)
            visualizer.add_frame(frame)

    # Check if object is grasped
    obj_pos_after, _ = p.getBasePositionAndOrientation(obj_id)
    ee_pos_grasp, _ = controller.kinematics.get_ee_pose()
    distance = np.linalg.norm(np.array(obj_pos_after) - np.array(ee_pos_grasp))

    print(f"  Object-EE distance: {distance:.3f}m")
    if distance < 0.15:
        print("  ✓ Object grasped!")
    else:
        print("  ⚠ Grasp may be weak")

    # ===== PHASE 4: Lift Object =====
    print("\n" + "=" * 70)
    print(" PHASE 4: Lifting Object".center(70))
    print("=" * 70)

    lift_height = 0.5
    print(f"  Lifting to {lift_height}m...")

    for step in range(40):
        t = step / 40.0
        ee_pos, ee_orn = controller.kinematics.get_ee_pose()
        target_pos = ee_pos.copy()
        target_pos[2] = grasp_height * (1 - t) + lift_height * t

        current_joints = env.get_joint_positions()
        target_joints = controller.kinematics.solve_ik(target_pos, ee_orn, current_joints)
        env.set_joint_positions(target_joints)
        env.step(n_steps=10)

        if record and step % 4 == 0:
            rgb, _, _ = camera.capture()
            frame = visualizer.draw_detection(rgb, 320, 240, f"Lifting ({step}/40)", 1.0)
            visualizer.add_frame(frame)

    obj_pos_lifted, _ = p.getBasePositionAndOrientation(obj_id)
    print(f"  Object height after lift: {obj_pos_lifted[2]:.3f}m")
    print(f"  ✓ Lift complete!")

    # ===== PHASE 5: Move to Drop Location =====
    print("\n" + "=" * 70)
    print(" PHASE 5: Moving to Drop Location".center(70))
    print("=" * 70)

    drop_location = np.array([0.5, -0.3, 0.4])
    print(f"  Target drop location: {drop_location}")

    for step in range(50):
        t = step / 50.0
        ee_pos, ee_orn = controller.kinematics.get_ee_pose()
        target_pos = ee_pos * (1 - t) + drop_location * t

        current_joints = env.get_joint_positions()
        target_joints = controller.kinematics.solve_ik(target_pos, ee_orn, current_joints)
        env.set_joint_positions(target_joints)
        env.step(n_steps=10)

        if record and step % 5 == 0:
            rgb, _, _ = camera.capture()
            frame = visualizer.draw_detection(rgb, 320, 240, f"Moving ({step}/50)", 1.0)
            visualizer.add_frame(frame)

    print(f"  ✓ Reached drop location")

    # ===== PHASE 6: Release Object =====
    print("\n" + "=" * 70)
    print(" PHASE 6: Releasing Object".center(70))
    print("=" * 70)

    print("  Opening gripper...")
    for step in range(20):
        open_gripper(env, target_width=0.04)
        env.step(n_steps=5)

        if record and step % 2 == 0:
            rgb, _, _ = camera.capture()
            frame = visualizer.draw_detection(rgb, 320, 240, f"Releasing ({step}/20)", 1.0)
            visualizer.add_frame(frame)

    print("  ✓ Object released!")

    # ===== PHASE 7: Retreat =====
    print("\n" + "=" * 70)
    print(" PHASE 7: Retreating".center(70))
    print("=" * 70)

    for step in range(30):
        ee_pos, ee_orn = controller.kinematics.get_ee_pose()
        target_pos = ee_pos.copy()
        target_pos[2] += 0.01

        current_joints = env.get_joint_positions()
        target_joints = controller.kinematics.solve_ik(target_pos, ee_orn, current_joints)
        env.set_joint_positions(target_joints)
        env.step(n_steps=10)

        if record and step % 3 == 0:
            rgb, _, _ = camera.capture()
            frame = visualizer.draw_detection(rgb, 320, 240, "Pick Complete!", 1.0)
            visualizer.add_frame(frame)

    print("  ✓ Retreat complete!")

    # Finish
    if record:
        visualizer.stop_recording()
        print(f"\n{'=' * 70}")
        print(f"Video saved: videos/{video_name}")
        print('=' * 70)

    obj_pos_final, _ = p.getBasePositionAndOrientation(obj_id)
    print(f"\nFinal object position: {obj_pos_final}")
    print(f"Drop location: {drop_location}")
    print(f"Distance from target: {np.linalg.norm(obj_pos_final[:2] - drop_location[:2]):.3f}m")

    print("\n" + "=" * 70)
    print(" PICK & PLACE COMPLETE! ".center(70))
    print("=" * 70)
    print("\nPress Enter to close...")

    try:
        input()
    except EOFError:
        pass

    env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="VisionTouch Complete Pick & Place Demo")
    parser.add_argument('--object', type=str, default='banana',
                        help='Target object name')
    parser.add_argument('--no-record', action='store_true',
                        help='Disable video recording')

    args = parser.parse_args()

    run_complete_pick_demo(
        target_object=args.object,
        record=not args.no_record
    )
