#!/usr/bin/env python3
"""
VisionTouch Showcase Demo - Runs visual servoing on all objects sequentially.
Creates a comprehensive video showing the system working on multiple objects.
"""

import sys
import time
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from visiontouch.simulation.environment import PandaEnvironment
from visiontouch.simulation.camera import WristCamera
from visiontouch.simulation.objects import YCBObjectLoader
from visiontouch.perception.sim_detector import SimulationDetector
from visiontouch.control.controller import ServoingController
from visiontouch.utils.visualization import Visualizer


def run_showcase():
    """Run demo on all objects and create showcase video."""

    print("=" * 70)
    print(" VisionTouch Visual Servoing Showcase".center(70))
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
        max_iterations=100, target_height=0.25
    )
    visualizer = Visualizer(output_dir="videos")

    # Start recording
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    video_name = f"showcase_{timestamp}.mp4"
    visualizer.start_recording(video_name, camera.width, camera.height)
    print(f"Recording showcase video: videos/{video_name}\n")

    objects_to_test = ['banana', 'mustard_bottle', 'cracker_box']
    total_trials = 0
    successful_trials = 0

    for obj_idx, obj_name in enumerate(objects_to_test):
        print(f"\n{'=' * 70}")
        print(f"  Trial {obj_idx + 1}/{len(objects_to_test)}: {obj_name}".center(70))
        print('=' * 70)

        # Spawn object
        env.reset()
        object_loader.remove_all_objects()

        # Try multiple times to get object in view
        for attempt in range(5):
            obj_id = object_loader.load_object(obj_name)

            # Let settle
            for _ in range(100):
                env.step()

            # Check if visible
            rgb, _, _ = camera.capture()
            detection = detector.detect(rgb, camera.width, camera.height)

            if detection.class_name != 'none':
                print(f"✓ Object visible at ({detection.pixel_x}, {detection.pixel_y})")
                break
            else:
                # Try again
                object_loader.remove_all_objects()

        if detection.class_name == 'none':
            print(f"✗ Object not visible after 5 attempts, skipping...")
            continue

        # Run servoing
        servoing = controller.servoing
        servoing.reset()

        print(f"Starting servoing from error={detection.pixel_x - 320:.1f}px...")

        converged = False
        for iteration in range(servoing.max_iterations):
            # Capture and detect
            rgb, _, _ = camera.capture()
            detection = detector.detect(rgb, camera.width, camera.height)

            # Visualize
            frame = visualizer.draw_detection(
                rgb, detection.pixel_x, detection.pixel_y,
                detection.class_name, detection.confidence
            )

            # Compute error
            error_x, error_y, error_norm = servoing.compute_error(
                detection.pixel_x, detection.pixel_y
            )

            frame = visualizer.draw_servoing_state(
                frame, error_x, error_y, error_norm, iteration
            )

            visualizer.add_frame(frame)

            # Print progress
            if iteration % 10 == 0:
                print(f"  Iter {iteration:3d}: error={error_norm:6.1f}px")

            # Check convergence
            if servoing.is_converged(error_norm):
                print(f"  ✓ Converged at iteration {iteration} (error={error_norm:.1f}px)")
                converged = True
                successful_trials += 1
                break

            # Servo
            velocity, _ = servoing.compute_simple_velocity(
                detection.pixel_x, detection.pixel_y
            )

            ee_pos, ee_orn = controller.kinematics.get_ee_pose()
            new_pos = ee_pos + velocity * 0.1
            new_pos[2] = max(new_pos[2], controller.target_height)

            current_joints = env.get_joint_positions()
            target_joints = controller.kinematics.solve_ik(new_pos, ee_orn, current_joints)
            env.set_joint_positions(target_joints)
            env.step(n_steps=50)

        total_trials += 1

        if not converged:
            print(f"  ✗ Did not converge (max iterations reached)")

        # Pause for 1 second between objects
        for _ in range(30):
            rgb, _, _ = camera.capture()
            frame = visualizer.draw_detection(
                rgb, detection.pixel_x, detection.pixel_y,
                f"{obj_name} - Complete!", 1.0
            )
            visualizer.add_frame(frame)

    # Finish
    visualizer.stop_recording()

    print(f"\n{'=' * 70}")
    print("  Showcase Complete!".center(70))
    print('=' * 70)
    print(f"\nResults:")
    print(f"  Successful trials: {successful_trials}/{total_trials}")
    print(f"  Success rate: {100*successful_trials/max(total_trials, 1):.1f}%")
    print(f"\nVideo saved: videos/{video_name}")
    print("\nPress Enter to close...")

    try:
        input()
    except EOFError:
        pass

    env.close()


if __name__ == '__main__':
    run_showcase()
