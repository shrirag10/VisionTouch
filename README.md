# VisionTouch: Vision-Guided Robotic Pick-and-Place

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![PyBullet](https://img.shields.io/badge/PyBullet-3.2+-green.svg)
![ROS2](https://img.shields.io/badge/ROS_2-Humble-orange.svg)

**Vision Transformer–driven robotic pick-and-place using IBVS in a two-table PyBullet simulation, with optional ROS 2 / RViz visualization**

</div>

---

## 🎯 Overview

VisionTouch is an active perception system for a **Franka Emika Panda** (7-DOF + gripper). A **Vision Transformer** (GroundingDINO / DINOv2 / SAM) detects objects, **Image-Based Visual Servoing** centres the target in the camera, and a **state machine** executes the full pick-and-place sequence.

### Pipeline

```
Camera → ViT Detector → IBVS Approach → Descend → Grasp → Lift → Move → Place
```

### Key Components

| Component | Technology |
|-----------|------------|
| **Simulation** | PyBullet (240 Hz, 20 solver iters, cone friction) |
| **Robot** | Franka Panda (7-DOF + parallel-jaw gripper) |
| **Detection** | GroundingDINO (zero-shot) / DINOv2+MLP / SAM / GT |
| **Camera** | Wrist-mounted (eye-in-hand) |
| **Control** | IBVS + IK + smooth-step motor trajectory |
| **Grasping** | Constraint-based (reliable in simulation) |
| **Environment** | Two-table layout (pick + place) |
| **ROS 2** | Joint state + camera bridge → RViz |

---

## 🚀 Quick Start

### Installation

```bash
cd VisionTouch
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### Pick-and-Place Demo

```bash
# Full demo — cycles all 5 objects
python scripts/demo.py --mode pick-place --detector gt

# Specific object with GroundingDINO
python scripts/demo.py --object mustard_bottle --mode pick-place --detector grounding

# Hover only
python scripts/demo.py --object foam_brick --mode hover
```

### With RViz (requires ROS 2)

```bash
python scripts/run_with_rviz.py --mode pick-place --detector gt
```

### Evaluation

```bash
python scripts/evaluate.py --trials 10 --detector gt --save-results results.json
```

---

## 📁 Project Structure

```
VisionTouch/
├── visiontouch/
│   ├── simulation/
│   │   ├── environment.py       # 240Hz PyBullet + two-table layout
│   │   ├── camera.py            # Wrist-mounted camera
│   │   └── objects.py           # YCB objects + material properties
│   ├── perception/
│   │   ├── detection.py         # Detection dataclass (shared interface)
│   │   ├── grounding_detector.py  # GroundingDINO (zero-shot)
│   │   ├── sam_detector.py      # SAM segmentation detector
│   │   ├── backbone.py          # DINOv2 feature extractor
│   │   ├── head.py              # Custom MLP head
│   │   ├── detector.py          # DINOv2 + MLP detector
│   │   ├── gt_detector.py       # Ground-truth segmentation
│   │   └── transforms.py        # Image preprocessing
│   ├── control/
│   │   ├── controller.py        # Visual servoing controller
│   │   ├── servoing.py          # IBVS implementation
│   │   ├── kinematics.py        # IK solver
│   │   ├── gripper.py           # Constraint-based grasping
│   │   └── pick_place.py        # Pick-and-place state machine
│   ├── ros/
│   │   └── bridge.py            # ROS 2 JointState + Image publisher
│   └── utils/
├── scripts/
│   ├── demo.py                  # Interactive demo (hover / pick-place)
│   ├── evaluate.py              # System evaluation
│   ├── run_with_rviz.py         # Launch with ROS 2 + RViz
│   └── generate_dataset.py      # Synthetic data generation
├── config/
│   ├── default.yaml             # Config parameters
│   └── visiontouch.rviz         # RViz configuration
└── models/
```

---

## 🔬 Technical Details

### Simulation Environment

- **240 Hz** physics with 4 sub-steps and 20 solver iterations
- **Two-table layout**: pick table (oak, front) + place table (walnut, right)
- **Material properties**: lateral/rolling/spinning friction, restitution, contact stiffness/damping
- Tables at z = 0.4m; objects spawn 5cm above pick table surface

### Object Detection (4 options)

| Detector | Method | Training | Speed |
|----------|--------|----------|-------|
| GroundingDINO | Text-prompted zero-shot | None | ~100ms |
| DINOv2 + MLP | Frozen ViT + trained head | Synthetic data | ~50ms |
| SAM | Automatic segmentation | None | ~200ms |
| Ground Truth | PyBullet segmentation mask | None | <1ms |

### Visual Servoing (IBVS)

```
error = image_center - detection_center
velocity = -λ · scale · error
```
EMA smoothing (α=0.3) for detection stability.

### Pick-and-Place State Machine

```
APPROACH (IBVS) → DESCEND → GRASP → LIFT → MOVE → PLACE → DONE
```

Smooth motor-driven trajectories with joint-space smooth-step interpolation: `s(t) = t²(3 − 2t)`.

### ROS 2 Bridge

Publishes from a daemon thread (no ROS build system needed):
- `/joint_states` (50 Hz) — arm + finger positions/velocities
- `/visiontouch/camera/image_raw` (10 Hz) — wrist camera RGB

---

## 🧱 YCB Objects

| Object | Shape | Color | GroundingDINO Prompt |
|--------|-------|-------|---------------------|
| Mustard Bottle | Cylinder | 🟡 Yellow | "yellow bottle" |
| Cracker Box | Box | 🔴 Red | "red box" |
| Banana | Capsule | 🟡 Lemon | "yellow banana" |
| Power Drill | Box | 🔵 Blue | "blue drill" |
| Foam Brick | Box | 🟢 Green | "green brick" |

---

## 👤 Author

**Shriman Raghav Srinivasan**

*Capstone Project: SR-CV-02 — Perception Engineer / Computer Vision Engineer*

## 📄 License

Academic and demonstration purposes.
