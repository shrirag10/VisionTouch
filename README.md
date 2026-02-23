# VisionTouch: Robot Pick-and-Place with Visual Servoing

VisionTouch is a robotic pick-and-place simulation environment built in PyBullet, featuring a Franka Emika Panda robot equipped with a wrist-mounted camera. It demonstrates high-precision grasping using **Image-Based Visual Servoing (IBVS)**.

The system uses camera feedback to continuously adjust the robot's end-effector velocity, ensuring accurate approaches to target objects even in the presence of localization noise or dynamic environments.

## Features

- **PyBullet Simulation**: Franka Emika Panda arm operating in a tabletop pick-and-place environment.
- **Image-Based Visual Servoing (IBVS)**: Closed-loop control that maps image-plane pixel errors directly to Cartesian velocities.
- **Multi-Object Scenes**: Support for spawning multiple YCB objects simultaneously and picking them sequentially.
- **Multiple Detectors**:
  - `GT`: Ground-Truth detector using simulation state and world-to-pixel projection geometry.
  - `Color`: HSV-based color segmentation detector.
  - `GroundingDINO / SAM`: Zero-shot vision foundation models for open-vocabulary detection.
- **Adaptive Grasping**: Dynamically adjusts grasp height based on the object's Z-coordinate to safely grasp both tall and flat objects without colliding.
- **ROS 2 + RViz Integration**: Bridge to publish joint states and camera images for real-time visualization in RViz.

---

## Installation

1. **Clone the repository:**
   ```bash
   git clone git@github.com:shrirag10/VisionTouch.git
   cd VisionTouch
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **(Optional) Advanced Perception Models:**
   For GroundingDINO and SAM detectors, download the pretrained weights into the `models/` directory.

---

## Usage

### 1. Multi-Object Demo (Default)
Spawns 3 random objects and picks them sequentially using Ground-Truth detection:
```bash
python3 scripts/demo.py --mode pick-place --detector gt
```

### 2. Single Object Target
Target a specific YCB object (e.g., `foam_brick`, `mustard_bottle`, `cracker_box`, `banana`, `power_drill`):
```bash
python3 scripts/demo.py --mode pick-place --detector gt --object foam_brick
```

### 3. Visual Servoing Only (Hover)
Track and hover over an object without grasping:
```bash
python3 scripts/demo.py --mode hover --detector gt --object banana
```

### 4. ROS 2 RViz Visualization
Launch the simulation alongside ROS 2 nodes for RViz visualization (requires ROS 2 Humble):
```bash
source /opt/ros/humble/setup.bash
python3 scripts/run_with_rviz.py --mode pick-place --detector gt
```

---

## Engineering Pitfalls & Technical Insights

During the development of the IBVS pick-and-place pipeline, we overcame several subtle challenges inherent in robotic vision and simulation. Here are the key pitfalls we resolved:

### 1. Inverted IBVS Velocity Mapping (The "Fleeing Robot" bug)
**The Pitfall:** The initial visual servoing controller mathematically mapped pixel errors to velocities using a standard convention, assuming $V_x \propto -E_x$ and $V_y \propto -E_y$. However, because the wrist camera points downwards (-Z world axis), its local X and Y axes are mirrored / rotated relative to the world frame. When the object was to the right of the image center, the computed velocity moved the robot further right, causing it to flee the object.
**The Solution:** We corrected the velocity mapping to account for the downward-pointing camera frame. An object appearing below the center ($E_y < 0$) requires moving forward ($+X$ world), and an object to the right ($E_x > 0$) requires moving right ($-Y$ world).

### 2. The "Short Object Crunch" (Fixed Grasp Heights)
**The Pitfall:** The pick-and-place sequence originally used a hardcoded Z-height for grasping (`0.44m`). While this worked for tall objects like the `mustard_bottle`, it caused the robot to ram its end-effector straight through shorter objects like the `foam_brick` or `banana`, resulting in severe physics glitches and failed grasps.
**The Solution:** We implemented **adaptive grasp height calculation**. The system now queries the target object's true Z-coordinate and dynamically computes an end-effector target ($Z_{obj} + 0.10m$ finger offset) before executing the final descent.

### 3. Wrist Camera FOV & Segmentation Blind Spots
**The Pitfall:** Initially, multi-object scenes failed frequently. The default camera Field of View (FOV) was $60^\circ$. At the scan height ($0.22m$ above the table), this resulted in a tiny visible radius of $~0.13m$. Target objects naturally spawned at the edges of the table were completely invisible to the camera. Furthermore, PyBullet's built-in segmentation rendering occasionally dropped objects located near the periphery.
**The Solution:**
1. **Widened FOV:** Increased the camera FOV to $90^\circ$, nearly doubling the visible radius to $0.22m$ and covering the spawn region.
2. **Projection Fallback Detector:** We rewrote the Ground-Truth detector. Instead of solely relying on PyBullet's buggy segmentation mask rendering, the detector now uses the camera's Column-Major View/Projection matrices to actively project the object's 3D world pose onto the 2D pixel plane. This guarantees a perfect 0-latency detection regardless of rendering artifacts.

### 4. Teleporting Objects (Premature Constraint Creation)
**The Pitfall:** Gripper grasping is handled via a point-to-point constraint in PyBullet. Originally, when `grasp()` was called, the constraint was created instantly, even if the end-effector was misaligned due to visual servoing parallax. This caused objects to violently "teleport" into the gripper fingers.
**The Solution:** Added a strict Euclidean proximity check (threshold $0.25m$). The constraint is aggressively aborted if the gripper is not sufficiently close to the object's center of mass, preventing physics explosions.

### 5. False Convergence on 0-Confidence Detections
**The Pitfall:** When an object temporarily left the frame, the detector would return `confidence = 0.0` but default the target pixel to the center of the image `(w/2, h/2)`. The visual servoing loop incorrectly interpreted this 0 error as "converged," prompting a premature blind descent into empty space.
**The Solution:** The servoing loop now explicitly filters detections where `confidence < 0.01`, skipping velocity updates and preventing false convergence states.

### 6. RViz Coordination
**The Pitfall:** Launching ROS 2 nodes in parallel with a heavy GUI simulation caused race conditions where the TF tree would broadcast before PyBullet finished initializing the physics engine.
**The Solution:** Staggered process spawning in `run_with_rviz.py` ensures the `robot_state_publisher` anchors to the `panda.urdf` securely before the PyBullet thread monopolizes the event loop.
