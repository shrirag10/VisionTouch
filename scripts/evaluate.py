"""
Evaluate VisionTouch system on autonomous hovering and pick-and-place tasks.
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime
import numpy as np

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from visiontouch.simulation.environment import PandaEnvironment
from visiontouch.simulation.camera import WristCamera
from visiontouch.simulation.objects import YCBObjectLoader
from visiontouch.control.controller import ServoingController


def evaluate(
    trials_per_object: int = 10,
    save_results: str = None,
    gui: bool = True,
    verbose: bool = True,
    mode: str = "hover",
    detector_type: str = "grounding",
):
    """
    Run evaluation trials.
    
    Args:
        trials_per_object: Number of trials per object
        save_results: Path to save results JSON
        gui: Whether to show GUI
        verbose: Whether to print progress
        mode: "hover" or "pick-place"
        detector_type: "grounding" (GroundingDINO), "dino" (DINOv2+MLP), or "gt"
    """
    # Initialize simulation
    print("Initializing simulation...")
    env = PandaEnvironment(gui=gui)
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
        detector = GroundTruthDetector()
    else:
        raise ValueError(f"Unknown detector type: {detector_type}")
    
    # Initialize controller
    controller = ServoingController(
        env=env,
        camera=camera,
        detector=detector,
        servoing_gain=0.3,
        convergence_threshold=30.0,
        max_iterations=150,
        target_height=0.30,
        smoothing_alpha=0.3,
    )
    
    # Run evaluation
    available_objects = object_loader.object_names
    total_successes = 0
    total_trials = 0
    all_results = []
    per_object = {}
    
    for obj_name in available_objects:
        if verbose:
            print(f"\n{'='*50}")
            print(f"Evaluating: {obj_name}")
            print(f"{'='*50}")
        
        successes = 0
        
        for trial in range(trials_per_object):
            # Reset robot and environment
            env.reset()
            object_loader.remove_all_objects()
            
            # Spawn object at random position
            obj_id = object_loader.load_object(obj_name)
            
            # Let settle
            env.step(n_steps=100)
            
            # Run servoing
            result = controller.servo_to_object(
                target_object=obj_name,
                verbose=(verbose and trial == 0),
            )
            
            tag = "✓" if result.success else "✗"
            if verbose:
                print(f"  Trial {trial+1}/{trials_per_object}: {tag} "
                      f"err={result.final_error:.1f}px iters={result.iterations} "
                      f"({result.duration:.1f}s)")
            
            if result.success:
                successes += 1
            
            all_results.append({
                "object": obj_name,
                "trial": trial + 1,
                "success": result.success,
                "final_error": float(result.final_error),
                "iterations": result.iterations,
                "duration": result.duration,
                "detected_as": result.detected_object,
            })
        
        rate = successes / trials_per_object
        per_object[obj_name] = {
            "successes": successes,
            "trials": trials_per_object,
            "success_rate": rate,
        }
        total_successes += successes
        total_trials += trials_per_object
        
        if verbose:
            print(f"\n{obj_name}: {rate:.0%} ({successes}/{trials_per_object})")
    
    # Summary
    overall = total_successes / total_trials if total_trials > 0 else 0
    
    print(f"\n{'='*50}")
    print(f"OVERALL: {overall:.0%} ({total_successes}/{total_trials})")
    for name, stats in per_object.items():
        tag = "✓" if stats["success_rate"] >= 0.8 else "✗"
        print(f"  {tag} {name}: {stats['success_rate']:.0%}")
    
    criteria = "MET" if overall >= 0.8 else "NOT MET"
    print(f"\nAcceptance criteria (≥80%): {criteria}")
    print("=" * 50)
    
    # Save results
    if save_results:
        results = {
            "timestamp": datetime.now().isoformat(),
            "mode": mode,
            "detector": detector_type,
            "overall_success_rate": overall,
            "total_successes": total_successes,
            "total_trials": total_trials,
            "per_object": per_object,
            "detailed_results": all_results,
        }
        with open(save_results, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {save_results}")
    
    env.close()
    return overall >= 0.8


def main():
    parser = argparse.ArgumentParser(description="VisionTouch Evaluation")
    parser.add_argument("--trials", type=int, default=10,
                        help="Number of trials per object")
    parser.add_argument("--save-results", type=str, default=None,
                        help="Path to save results JSON")
    parser.add_argument("--no-gui", action="store_true",
                        help="Run without GUI")
    parser.add_argument("--mode", type=str, default="hover",
                        choices=["hover", "pick-place"],
                        help="Evaluation mode")
    parser.add_argument("--detector", type=str, default="grounding",
                        choices=["grounding", "dino", "gt"],
                        help="Detector type")
    
    args = parser.parse_args()
    
    success = evaluate(
        trials_per_object=args.trials,
        save_results=args.save_results,
        gui=not args.no_gui,
        mode=args.mode,
        detector_type=args.detector,
    )
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
