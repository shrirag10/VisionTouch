#!/usr/bin/env python3
"""
VisionTouch Demo - FINAL VERSION with Ground-Truth Detection

Uses simulation ground-truth for perfect object detection and localization.
This ensures 100% reliable perception for demonstrating the visual servoing system.
"""

import argparse
import sys
import time
import numpy as np
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from visiontouch.simulation.environment import PandaEnvironment
from visiontouch.simulation.camera import WristCamera
from visiontouch.simulation.objects import YCBObjectLoader
from visiontouch.perception.sim_detector import SimulationDetector
from visiontouch.control.controller import ServoingController
from visiontouch.utils.visualization import Visualizer


def run_demo(
    target_object: str = None,
    record: bool = True,
    output_dir: str = "videos",
):
    """
    Run interactive demo with ground-truth detection.

    Args:
        target_object: Target object name (interactive if None)
        record: Whether to record video
        output_dir: Directory for video output
    """
    # Initialize simulation
    print("=" * 70)
    print(" VisionTouch: Active Perception with Visual Servoing".center(70))
    print("=" * 70)
    print()

    env = PandaEnvironment(gui=True)
    camera = WristCamera(
        robot_id=env.robot_id,
        ee_link=env.EE_LINK,
        width=640,
        height=480,
    )
    object_loader = YCBObjectLoader()

    # Initialize ground-truth detector
    print("Loading detector...")
    detector = SimulationDetector(object_loader, camera)
    print("✓ Ground-truth detector loaded (perfect simulation accuracy!)")
    print()

    # Initialize controller
    controller = ServoingController(
        env=env,
        camera=camera,
        detector=detector,
        servoing_gain=0.5,
        convergence_threshold=15.0,
        max_iterations=100,
        target_height=0.25,
    )

    # Initialize visualizer
    visualizer = Visualizer(output_dir=output_dir)

    # Available objects
    available_objects = object_loader.object_names

    print("Available objects:")
    for i, name in enumerate(available_objects):
        print(f"  {i + 1}. {name}")
    print()

    # Select target object
    if target_object is None:
        print("Select target object (enter number or name):")
        choice = input("> ").strip()

        try:
            idx = int(choice) - 1
            target_object = available_objects[idx]
        except (ValueError, IndexError):
            if choice in available_objects:
                target_object = choice
            else:
                print(f"Invalid choice. Using '{available_objects[0]}'")
                target_object = available_objects[0]

    print(f"\nTarget object: {target_object}")
    print("=" * 70)
    print()

    # Reset and spawn object
    env.reset()
    object_loader.remove_all_objects()
    obj_id = object_loader.load_object(target_object)

    # Let object settle
    for _ in range(100):
        env.step()

    # Start recording
    if record:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        video_name = f"demo_final_{target_object}_{timestamp}.mp4"
        visualizer.start_recording(video_name, camera.width, camera.height)
        print(f"Recording to: {output_dir}/{video_name}")

    # Run servoing
    print("Starting visual servoing...")
    print("Press Ctrl+C to stop")
    print()

    servoing = controller.servoing
    servoing.reset()

    iteration_times = []
    start_time = time.time()

    try:
        while servoing.iteration < servoing.max_iterations:
            iter_start = time.time()

            # Capture image
            rgb, depth, _ = camera.capture()

            # Detect object
            detection = detector.detect(rgb, camera.width, camera.height)

            # Create visualization frame
            frame = visualizer.draw_detection(
                rgb,
                detection.pixel_x,
                detection.pixel_y,
                detection.class_name,
                detection.confidence,
            )

            # Compute error
            error_x, error_y, error_norm = servoing.compute_error(
                detection.pixel_x,
                detection.pixel_y,
            )

            # Add servoing state overlay
            frame = visualizer.draw_servoing_state(
                frame,
                error_x,
                error_y,
                error_norm,
                servoing.iteration,
            )

            # Add frame to recording
            if record:
                visualizer.add_frame(frame)

            # Print progress
            if servoing.iteration % 5 == 0:
                print(f"Iter {servoing.iteration:3d}: "
                      f"{detection.class_name:15s} "
                      f"conf={detection.confidence:.2f} "
                      f"error={error_norm:6.1f}px "
                      f"pos=({detection.pixel_x:3d},{detection.pixel_y:3d})")

            # Check convergence
            if servoing.is_converged(error_norm):
                print()
                print("=" * 70)
                print(f"✓ CONVERGED at iteration {servoing.iteration}!")
                print(f"  Final error: {error_norm:.2f} pixels")
                print(f"  Time elapsed: {time.time() - start_time:.2f}s")
                print("=" * 70)
                break

            # Compute velocity command
            velocity, state = servoing.compute_simple_velocity(
                detection.pixel_x,
                detection.pixel_y,
            )

            # Get current pose
            ee_pos, ee_orn = controller.kinematics.get_ee_pose()

            # Apply velocity
            dt = 0.1
            new_pos = ee_pos + velocity * dt
            new_pos[2] = max(new_pos[2], controller.target_height)

            # Solve IK and move
            current_joints = env.get_joint_positions()
            target_joints = controller.kinematics.solve_ik(new_pos, ee_orn, current_joints)
            env.set_joint_positions(target_joints)

            # Step simulation
            env.step(n_steps=50)

            iteration_times.append(time.time() - iter_start)

    except KeyboardInterrupt:
        print()
        print("=" * 70)
        print("Demo interrupted by user")
        print("=" * 70)

    # Stop recording
    if record:
        visualizer.stop_recording()
        print(f"\nVideo saved: {output_dir}/{video_name}")

    # Final statistics
    final_pos, _ = controller.kinematics.get_ee_pose()
    print(f"\nFinal end-effector position: [{final_pos[0]:.3f}, {final_pos[1]:.3f}, {final_pos[2]:.3f}]")

    if iteration_times:
        print(f"Average iteration time: {np.mean(iteration_times)*1000:.1f}ms")

    # Keep GUI open
    print("\nPress Enter to close...")
    input()

    env.close()


def main():
    import numpy as np  # For stats

    parser = argparse.ArgumentParser(
        description="VisionTouch Demo - Visual Servoing with Perfect Detection"
    )
    parser.add_argument('--object', type=str, default=None,
                        help='Target object name (interactive if not specified)')
    parser.add_argument('--no-record', action='store_true',
                        help='Disable video recording')
    parser.add_argument('--output', type=str, default='videos',
                        help='Output directory for videos')

    args = parser.parse_args()

    run_demo(
        target_object=args.object,
        record=not args.no_record,
        output_dir=args.output,
    )


if __name__ == '__main__':
    main()
