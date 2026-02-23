#!/usr/bin/env python3
"""
Interactive demo for VisionTouch pick-and-place.

Modes:
  hover:      Robot servos to hover above target object
  pick-place: Robot picks up object and places it at target location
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
from visiontouch.control.controller import ServoingController
from visiontouch.control.pick_place import PickPlaceController
from visiontouch.utils.visualization import Visualizer


def run_demo(
    target_object: str = None,
    mode: str = "pick-place",
    detector_type: str = "grounding",
    record: bool = True,
    output_dir: str = "videos",
    duration: float = 300.0,
):
    """
    Run interactive demo.

    Args:
        target_object: Target object name (cycles all objects if None)
        mode: "hover" or "pick-place"
        detector_type: "grounding", "dino", or "gt"
        record: Whether to record video
        output_dir: Directory for video output
        duration: Total seconds to run before pausing for input
    """
    print("=" * 50)
    print("VisionTouch Pick-and-Place Demo")
    print("=" * 50)

    # Initialize simulation
    print("\nInitializing simulation...")
    env = PandaEnvironment(gui=True)
    camera = WristCamera(
        robot_id=env.robot_id,
        ee_link=env.EE_LINK,
        width=640,
        height=480,
    )
    object_loader = YCBObjectLoader()

    # Initialize detector
    if detector_type == "grounding":
        print("Loading GroundingDINO detector...")
        from visiontouch.perception.grounding_detector import GroundingDINODetector
        detector = GroundingDINODetector()
    elif detector_type == "dino":
        print("Loading DINOv2 detector...")
        from visiontouch.perception.detector import ObjectDetector
        detector = ObjectDetector(checkpoint_path="models/perception_head.pth")
    elif detector_type == "gt":
        print("Using ground-truth segmentation detector...")
        from visiontouch.perception.gt_detector import GroundTruthDetector
        detector = GroundTruthDetector(camera=camera)

    # Build the object cycle list
    available_objects = object_loader.object_names
    objects_to_run = [target_object] if target_object else available_objects

    print(f"\nMode:     {mode}")
    print(f"Detector: {detector_type}")
    print(f"Objects:  {', '.join(objects_to_run)}")
    print(f"Duration: {int(duration)}s")
    print("=" * 50)

    # Build controller(s)
    if mode == "pick-place":
        place_pos = (
            YCBObjectLoader.PLACE_TARGET['x'],
            YCBObjectLoader.PLACE_TARGET['y'],
            YCBObjectLoader.PLACE_TARGET['z'],
        )
        controller = PickPlaceController(
            env=env,
            camera=camera,
            detector=detector,
            servoing_gain=0.8,
            convergence_threshold=30.0,
            max_servo_iterations=200,
            hover_height=0.62,
            grasp_height=0.44,
            lift_height=0.70,
            place_position=place_pos,
            step_sleep=1 / 120,  # ~120 Hz — arm motion visible in real-time
        )
    else:
        controller = ServoingController(
            env=env,
            camera=camera,
            detector=detector,
            servoing_gain=0.8,
            convergence_threshold=30.0,
            max_iterations=200,
            target_height=0.62,
        )

    end_time = time.time() + duration
    trial = 0
    successes = 0
    total_picks = 0

    # Fixed spawn positions for multi-object scenes (non-overlapping, within camera FOV)
    MULTI_SPAWN_POSITIONS = [
        np.array([0.45, -0.10, 0.45]),   # left-front
        np.array([0.50,  0.10, 0.45]),   # right-center
        np.array([0.55, -0.00, 0.45]),   # center-back
    ]

    print(f"\nRunning demo for {int(duration)}s — start your screen recorder now!\n")

    while time.time() < end_time:
        trial += 1
        remaining = int(end_time - time.time())

        # Reset robot to home
        env.reset()
        object_loader.remove_all_objects()

        if target_object:
            # ── Single-object mode ────────────────────────────────────────
            obj_name = target_object
            print(f"\n[Trial {trial}] Object: {obj_name}  (~{remaining}s remaining)")
            obj_id = object_loader.load_object(obj_name)
            env.step(n_steps=100)

            if mode == "pick-place":
                result = controller.pick_and_place(obj_name, object_id=obj_id, verbose=True)
                total_picks += 1
                if result.success:
                    successes += 1
                print(f"  {'✓ SUCCESS' if result.success else '✗ FAILED'}  "
                      f"grasp={'✓' if result.grasp_success else '✗'}  "
                      f"place={'✓' if result.place_success else '✗'}  "
                      f"({result.duration:.1f}s)")
            else:
                result = controller.servo_to_object(obj_name, verbose=True)
                total_picks += 1
                if result.success:
                    successes += 1
                print(f"  {'✓ SUCCESS' if result.success else '✗ FAILED'}  "
                      f"err={result.final_error:.1f}px  ({result.duration:.1f}s)")

        else:
            # ── Multi-object mode ─────────────────────────────────────────
            # Pick up to 3 objects from the available pool
            import random
            scene_objects = random.sample(available_objects, min(3, len(available_objects)))
            print(f"\n[Scene {trial}] Spawning {len(scene_objects)} objects: "
                  f"{', '.join(scene_objects)}  (~{remaining}s remaining)")

            # Spawn all objects at fixed positions
            spawned = []  # list of (name, body_id)
            for i, obj_name in enumerate(scene_objects):
                pos = MULTI_SPAWN_POSITIONS[i]
                obj_id = object_loader.load_object(obj_name, position=pos)
                spawned.append((obj_name, obj_id))
                print(f"  Spawned {obj_name} (id={obj_id}) at [{pos[0]:.2f}, {pos[1]:.2f}]")

            # Let objects settle on table
            env.step(n_steps=120)

            # Pick each object sequentially
            for obj_name, obj_id in spawned:
                if time.time() >= end_time:
                    break

                print(f"\n  >>> Picking: {obj_name} (id={obj_id})")
                total_picks += 1

                if mode == "pick-place":
                    result = controller.pick_and_place(
                        obj_name, object_id=obj_id, verbose=True,
                    )
                    if result.success:
                        successes += 1
                    print(f"  {'✓' if result.success else '✗'}  "
                          f"grasp={'✓' if result.grasp_success else '✗'}  "
                          f"place={'✓' if result.place_success else '✗'}  "
                          f"({result.duration:.1f}s)")
                else:
                    result = controller.servo_to_object(
                        obj_name, object_id=obj_id, verbose=True,
                    )
                    if result.success:
                        successes += 1
                    print(f"  {'✓' if result.success else '✗'}  "
                          f"err={result.final_error:.1f}px  ({result.duration:.1f}s)")

                # Reset arm to home between picks so scan pose works
                env.reset()
                time.sleep(0.5)

        # Brief pause so the end-state is visible before the next trial
        time.sleep(2)

    print(f"\n{'=' * 50}")
    print(f"Demo complete — {successes}/{total_picks} picks successful")
    print(f"{'=' * 50}")

    # Keep GUI open for user to close
    print("\nPress Enter to close...")
    try:
        input()
    except EOFError:
        pass
    env.close()


def main():
    parser = argparse.ArgumentParser(description="VisionTouch Demo")
    parser.add_argument("--object", type=str, default=None,
                        help="Target object name (cycles all objects if not set)")
    parser.add_argument("--mode", type=str, default="pick-place",
                        choices=["hover", "pick-place"],
                        help="Demo mode")
    parser.add_argument("--detector", type=str, default="grounding",
                        choices=["grounding", "dino", "gt"],
                        help="Detector type")
    parser.add_argument("--no-record", action="store_true",
                        help="Disable recording")
    parser.add_argument("--output", type=str, default="videos",
                        help="Video output directory")
    parser.add_argument("--duration", type=float, default=300.0,
                        help="Seconds to run the demo loop (default: 300)")

    args = parser.parse_args()

    run_demo(
        target_object=args.object,
        mode=args.mode,
        detector_type=args.detector,
        record=not args.no_record,
        output_dir=args.output,
        duration=args.duration,
    )


if __name__ == "__main__":
    main()
