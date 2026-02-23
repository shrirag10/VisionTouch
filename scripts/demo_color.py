#!/usr/bin/env python3
"""
Interactive demo for VisionTouch using fast color-based detection.

This version uses simple HSV color matching for instant, training-free detection.
Much faster than SAM and more reliable than the poorly-trained DINOv2 model.
"""

import argparse
import sys
import time
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from visiontouch.simulation.environment import PandaEnvironment
from visiontouch.simulation.camera import WristCamera
from visiontouch.simulation.objects import YCBObjectLoader
from visiontouch.perception.color_detector import ColorBasedDetector
from visiontouch.control.controller import ServoingController
from visiontouch.utils.visualization import Visualizer


def run_demo(
    target_object: str = None,
    record: bool = True,
    output_dir: str = "videos",
):
    """
    Run interactive demo with color-based detection.

    Args:
        target_object: Target object name (interactive if None)
        record: Whether to record video
        output_dir: Directory for video output
    """
    # Initialize simulation
    print("Initializing VisionTouch Demo with Color Detection...")
    print("=" * 50)

    env = PandaEnvironment(gui=True)
    camera = WristCamera(
        robot_id=env.robot_id,
        ee_link=env.EE_LINK,
        width=640,
        height=480,
    )
    object_loader = YCBObjectLoader()

    # Initialize color detector (no training needed!)
    print("\nLoading color-based object detector...")
    detector = ColorBasedDetector(min_area=500)
    print("✓ Color detector loaded (instant, no training required!)")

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

    print("\nAvailable objects:")
    for i, name in enumerate(available_objects):
        print(f"  {i + 1}. {name}")

    # Select target object
    if target_object is None:
        print("\nSelect target object (enter number or name):")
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
    print("=" * 50)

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
        video_name = f"demo_color_{target_object}_{timestamp}.mp4"
        visualizer.start_recording(video_name, camera.width, camera.height)

    # Run servoing with frame capture
    print("\nStarting visual servoing with color detection...")
    print("Press Ctrl+C to stop\n")

    servoing = controller.servoing
    servoing.reset()

    try:
        while servoing.iteration < servoing.max_iterations:
            # Capture image
            rgb, depth, _ = camera.capture()

            # Detect object using color matching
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
                      f"Detected {detection.class_name} ({detection.confidence:.2f}), "
                      f"Error: {error_norm:.1f}px")

            # Check convergence
            if servoing.is_converged(error_norm):
                print(f"\n✓ CONVERGED at iteration {servoing.iteration}!")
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

    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user.")

    # Stop recording
    if record:
        visualizer.stop_recording()
        print(f"\nVideo saved to: {output_dir}/{video_name}")

    # Final state
    final_pos, _ = controller.kinematics.get_ee_pose()
    print(f"\nFinal EE position: {final_pos}")

    # Keep GUI open for viewing
    print("\nPress Enter to close...")
    input()

    env.close()


def main():
    parser = argparse.ArgumentParser(description="VisionTouch Demo with Color Detection")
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
