#!/usr/bin/env python3
"""
Generate synthetic training dataset for VisionTouch perception head.

Creates images along simulated servoing trajectories for motion-robust training.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from tqdm import tqdm
import numpy as np
import cv2

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from visiontouch.simulation.environment import PandaEnvironment
from visiontouch.simulation.camera import WristCamera
from visiontouch.simulation.objects import YCBObjectLoader


def generate_trajectory_poses(object_pos: np.ndarray, num_waypoints: int = 5) -> list:
    """
    Generate a sequence of robot poses simulating servoing toward an object.
    
    Args:
        object_pos: Target object position [x, y, z]
        num_waypoints: Number of waypoints in trajectory
        
    Returns:
        List of joint position arrays representing servoing path
    """
    trajectories = []
    
    # Starting poses - distributed around the workspace
    start_offsets = [
        [-0.15, -0.1, 0.0],
        [0.15, -0.1, 0.0],
        [-0.1, 0.15, 0.0],
        [0.1, 0.15, 0.0],
        [0.0, -0.15, 0.0],
        [0.0, 0.15, 0.0],
        [-0.12, 0.08, 0.0],
        [0.12, -0.08, 0.0],
    ]
    
    # Base poses that look down - different arm configurations
    base_configs = [
        [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785],
        [0.0, -0.5, 0.0, -2.5, 0.0, 2.0, 0.785],
        [-0.2, -0.6, 0.1, -2.3, 0.0, 1.7, 0.5],
        [0.3, -0.7, -0.1, -2.4, 0.1, 1.8, 0.7],
    ]
    
    # Generate trajectory from random start offset toward center
    start_offset = start_offsets[np.random.randint(len(start_offsets))]
    base = np.array(base_configs[np.random.randint(len(base_configs))])
    
    for i in range(num_waypoints):
        # Interpolate from offset to center (object)
        t = i / max(1, num_waypoints - 1)  # t goes from 0 to 1
        
        # Start with more offset, end centered
        current_offset = np.array(start_offset) * (1 - t)
        
        # Apply offset to joint 1 (base rotation) and joint 2 (shoulder)
        pose = base.copy()
        pose[0] += current_offset[0] * 2  # Base rotation offset
        pose[1] += current_offset[1] * 0.5  # Shoulder offset
        
        # Add small random noise to simulate real motion
        noise = np.random.uniform(-0.05, 0.05, 7)
        pose += noise
        
        trajectories.append(pose.tolist())
    
    return trajectories


def generate_dataset_with_trajectories(
    output_dir: str,
    num_samples: int,
    split: str = "train",
    gui: bool = False,
    min_object_pixels: int = 400,
    samples_per_trajectory: int = 4,
):
    """
    Generate dataset with samples along servoing trajectories.
    
    Args:
        output_dir: Directory to save data
        num_samples: Number of samples to generate
        split: Dataset split name
        gui: Whether to show GUI
        min_object_pixels: Minimum object pixels for valid sample
        samples_per_trajectory: Samples per trajectory (motion diversity)
    """
    output_path = Path(output_dir) / split
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Initializing simulation (GUI={gui})...")
    env = PandaEnvironment(gui=gui)
    camera = WristCamera(
        robot_id=env.robot_id,
        ee_link=env.EE_LINK,
        width=640,
        height=480,
    )
    object_loader = YCBObjectLoader()
    
    labels = []
    
    # Workspace bounds
    workspace_x = (0.35, 0.65)
    workspace_y = (-0.25, 0.25)
    
    print(f"Generating {num_samples} samples for {split} split with trajectory augmentation...")
    
    attempts = 0
    max_attempts = num_samples * 6
    
    pbar = tqdm(total=num_samples)
    sample_idx = 0
    
    # Track class balance
    class_counts = {name: 0 for name in object_loader.object_names}
    target_per_class = num_samples // len(object_loader.object_names) + 1
    
    while sample_idx < num_samples and attempts < max_attempts:
        attempts += 1
        
        # Remove previous objects
        object_loader.remove_all_objects()
        
        # Select object class to balance dataset
        # Prioritize underrepresented classes
        min_class = min(class_counts, key=class_counts.get)
        if class_counts[min_class] < target_per_class:
            object_name = min_class
        else:
            object_name = np.random.choice(object_loader.object_names)
        
        # Random object position
        obj_x = np.random.uniform(*workspace_x)
        obj_y = np.random.uniform(*workspace_y)
        obj_pos = np.array([obj_x, obj_y, 0.05])
        
        obj_id = object_loader.load_object(
            object_name,
            position=obj_pos.tolist()
        )
        
        # Let object settle
        env.step(50)
        
        obj_info = object_loader.get_object_info(obj_id)
        class_id = obj_info['class_id']
        
        # Generate trajectory toward object
        trajectory = generate_trajectory_poses(obj_pos, samples_per_trajectory)
        
        # Sample along trajectory
        for pose_idx, joint_pos in enumerate(trajectory):
            if sample_idx >= num_samples:
                break
            
            try:
                # Use set_joint_positions instead of reset (faster)
                env.set_joint_positions(np.array(joint_pos))
                env.step(30)
                
                # Capture image
                rgb, depth, seg = camera.capture()
                
                # Find object in image
                obj_mask = seg == obj_id
                pixel_count = obj_mask.sum()
                
                if pixel_count >= min_object_pixels:
                    ys, xs = np.where(obj_mask)
                    center_x = int(xs.mean())
                    center_y = int(ys.mean())
                    
                    margin = 20
                    if (margin < center_x < camera.width - margin and
                        margin < center_y < camera.height - margin):
                        
                        norm_cx = center_x / camera.width
                        norm_cy = center_y / camera.height
                        
                        # Save image
                        img_filename = f"{split}_{sample_idx:05d}.png"
                        img_path = output_path / img_filename
                        cv2.imwrite(str(img_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                        
                        # Store label with trajectory info
                        labels.append({
                            'filename': img_filename,
                            'class_id': class_id,
                            'class_name': object_name,
                            'center_x': norm_cx,
                            'center_y': norm_cy,
                            'pixel_count': int(pixel_count),
                            'trajectory_position': pose_idx / max(1, len(trajectory) - 1),
                        })
                        
                        sample_idx += 1
                        class_counts[object_name] += 1
                        pbar.update(1)
            
            except Exception as e:
                continue
    
    pbar.close()
    
    # Save labels
    labels_path = output_path / "labels.json"
    with open(labels_path, 'w') as f:
        json.dump(labels, f, indent=2)
    
    print(f"\nSaved {len(labels)} samples to {output_path}")
    print(f"Labels saved to {labels_path}")
    print(f"Success rate: {len(labels) / max(1, attempts) * 100:.1f}% ({len(labels)}/{attempts} attempts)")
    
    print("\nClass distribution:")
    for name, count in class_counts.items():
        print(f"  {name}: {count}")
    
    env.close()


def main():
    parser = argparse.ArgumentParser(description="Generate training dataset with trajectory augmentation")
    parser.add_argument('--output', type=str, default='data/synthetic',
                        help='Output directory')
    parser.add_argument('--train-samples', type=int, default=2000,
                        help='Number of training samples')
    parser.add_argument('--val-samples', type=int, default=500,
                        help='Number of validation samples')
    parser.add_argument('--gui', action='store_true',
                        help='Show GUI during generation')
    parser.add_argument('--min-pixels', type=int, default=400,
                        help='Minimum object pixels')
    parser.add_argument('--traj-samples', type=int, default=4,
                        help='Samples per trajectory')
    
    args = parser.parse_args()
    
    # Clear old data
    output_path = Path(args.output)
    if output_path.exists():
        print(f"Clearing old data in {args.output}...")
        import shutil
        shutil.rmtree(output_path)
    
    # Generate training set
    generate_dataset_with_trajectories(
        output_dir=args.output,
        num_samples=args.train_samples,
        split="train",
        gui=args.gui,
        min_object_pixels=args.min_pixels,
        samples_per_trajectory=args.traj_samples,
    )
    
    # Generate validation set
    generate_dataset_with_trajectories(
        output_dir=args.output,
        num_samples=args.val_samples,
        split="val",
        gui=args.gui,
        min_object_pixels=args.min_pixels,
        samples_per_trajectory=args.traj_samples,
    )
    
    print("\nDataset generation complete!")


if __name__ == '__main__':
    main()
