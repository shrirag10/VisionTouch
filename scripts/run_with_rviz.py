#!/usr/bin/env python3
"""
Launch script for VisionTouch with RViz visualization.

Starts:
  1. robot_state_publisher  (URDF → TF)
  2. rviz2                  (3-D visualization)
  3. VisionTouch demo       (PyBullet + ROS bridge)

Usage:
  python scripts/run_with_rviz.py                          # defaults
  python scripts/run_with_rviz.py --object foam_brick      # specific object
  python scripts/run_with_rviz.py --mode hover             # hover only
  python scripts/run_with_rviz.py --no-rviz                # skip RViz
"""

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RVIZ_CONFIG  = PROJECT_ROOT / "config" / "visiontouch.rviz"
PANDA_URDF   = None  # resolved at runtime from pybullet_data


def _find_panda_urdf() -> str:
    """Locate the Panda URDF shipped with pybullet_data."""
    import pybullet_data
    urdf = Path(pybullet_data.getDataPath()) / "franka_panda" / "panda.urdf"
    if urdf.exists():
        return str(urdf)
    raise FileNotFoundError("Could not find franka_panda/panda.urdf in pybullet_data")


def main():
    parser = argparse.ArgumentParser(description="VisionTouch + RViz launcher")
    parser.add_argument("--object",   type=str,   default=None,
                        help="Target object name")
    parser.add_argument("--mode",     type=str,   default="pick-place",
                        choices=["hover", "pick-place"])
    parser.add_argument("--detector", type=str,   default="grounding",
                        choices=["grounding", "dino", "gt"])
    parser.add_argument("--duration", type=float, default=300.0,
                        help="Demo duration in seconds")
    parser.add_argument("--no-rviz",  action="store_true",
                        help="Skip launching RViz")
    args = parser.parse_args()

    children: list[subprocess.Popen] = []

    def _cleanup(sig=None, frame=None):
        for proc in children:
            try:
                proc.terminate()
            except Exception:
                pass
        time.sleep(0.5)
        for proc in children:
            try:
                proc.kill()
            except Exception:
                pass
        sys.exit(0)

    signal.signal(signal.SIGINT,  _cleanup)
    signal.signal(signal.SIGTERM, _cleanup)

    # ── 1.  robot_state_publisher ─────────────────────────────────────────
    urdf_path = _find_panda_urdf()
    with open(urdf_path) as f:
        urdf_xml = f.read()

    print(f"[launcher] Starting robot_state_publisher  (URDF: {urdf_path})")
    rsp = subprocess.Popen(
        [
            "ros2", "run", "robot_state_publisher", "robot_state_publisher",
            "--ros-args",
            "-p", f"robot_description:={urdf_xml}",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    children.append(rsp)
    time.sleep(1)

    # ── 2.  rviz2 ─────────────────────────────────────────────────────────
    if not args.no_rviz:
        rviz_cfg = str(RVIZ_CONFIG) if RVIZ_CONFIG.exists() else ""
        rviz_cmd = ["ros2", "run", "rviz2", "rviz2"]
        if rviz_cfg:
            rviz_cmd += ["-d", rviz_cfg]
        print(f"[launcher] Starting rviz2")
        rviz = subprocess.Popen(
            rviz_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        children.append(rviz)
        time.sleep(2)

    # ── 3.  VisionTouch demo (in-process) ─────────────────────────────────
    print("[launcher] Starting VisionTouch demo + ROS bridge")

    from visiontouch.simulation.environment import PandaEnvironment
    from visiontouch.simulation.camera import WristCamera
    from visiontouch.simulation.objects import YCBObjectLoader
    from visiontouch.control.pick_place import PickPlaceController
    from visiontouch.control.controller import ServoingController
    from visiontouch.ros.bridge import ROSBridge

    env = PandaEnvironment(gui=True)
    camera = WristCamera(robot_id=env.robot_id, ee_link=env.EE_LINK)
    object_loader = YCBObjectLoader()

    # Start ROS bridge
    bridge = ROSBridge(robot_id=env.robot_id, camera=camera)
    bridge.start()

    # Detector
    if args.detector == "grounding":
        from visiontouch.perception.grounding_detector import GroundingDINODetector
        detector = GroundingDINODetector()
    elif args.detector == "dino":
        from visiontouch.perception.detector import ObjectDetector
        detector = ObjectDetector(checkpoint_path="models/perception_head.pth")
    else:
        from visiontouch.perception.gt_detector import GroundTruthDetector
        detector = GroundTruthDetector(camera=camera)

    # Controller
    place_pos = (
        YCBObjectLoader.PLACE_TARGET["x"],
        YCBObjectLoader.PLACE_TARGET["y"],
        YCBObjectLoader.PLACE_TARGET["z"],
    )

    if args.mode == "pick-place":
        controller = PickPlaceController(
            env=env, camera=camera, detector=detector,
            servoing_gain=0.8, convergence_threshold=30.0,
            max_servo_iterations=200,
            hover_height=0.62, grasp_height=0.44, lift_height=0.70,
            place_position=place_pos,
            step_sleep=1 / 120,
        )
    else:
        controller = ServoingController(
            env=env, camera=camera, detector=detector,
            servoing_gain=0.8, convergence_threshold=30.0,
            max_iterations=200, target_height=0.62,
        )

    # Multi-object spawn positions
    import numpy as np_
    import random as rng
    SPAWN_POS = [
        np_.array([0.45, -0.10, 0.45]),
        np_.array([0.50,  0.10, 0.45]),
        np_.array([0.55, -0.00, 0.45]),
    ]

    # Run demo loop
    available = object_loader.object_names
    end_time = time.time() + args.duration
    trial = 0

    try:
        while time.time() < end_time:
            trial += 1
            env.reset()
            object_loader.remove_all_objects()

            if args.object:
                # Single-object mode
                obj_name = args.object
                print(f"\n[Trial {trial}] {obj_name}")
                obj_id = object_loader.load_object(obj_name)
                env.step(n_steps=100)

                if args.mode == "pick-place":
                    result = controller.pick_and_place(
                        obj_name, object_id=obj_id, verbose=True)
                else:
                    result = controller.servo_to_object(
                        obj_name, object_id=obj_id, verbose=True)
                tag = "✓" if result.success else "✗"
                print(f"  {tag}")
            else:
                # Multi-object scene
                scene = rng.sample(available, min(3, len(available)))
                print(f"\n[Scene {trial}] {', '.join(scene)}")
                spawned = []
                for i, name in enumerate(scene):
                    oid = object_loader.load_object(name, position=SPAWN_POS[i])
                    spawned.append((name, oid))
                env.step(n_steps=120)

                for name, oid in spawned:
                    if time.time() >= end_time:
                        break
                    print(f"\n  >>> Picking: {name}")
                    if args.mode == "pick-place":
                        result = controller.pick_and_place(
                            name, object_id=oid, verbose=True)
                    else:
                        result = controller.servo_to_object(
                            name, object_id=oid, verbose=True)
                    tag = "✓" if result.success else "✗"
                    print(f"  {tag}")
                    env.reset()
                    time.sleep(0.5)

            time.sleep(2)

    except KeyboardInterrupt:
        pass

    print("\nShutting down...")
    bridge.stop()
    env.close()
    _cleanup()


if __name__ == "__main__":
    main()
