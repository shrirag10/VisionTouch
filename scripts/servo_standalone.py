#!/usr/bin/env python3
"""
Standalone visual servoing script.
Self-contained: sets up sim, auto-calibrates, runs servoing, reports results.
No external module dependencies beyond PyBullet + numpy.
"""

import pybullet as p
import pybullet_data
import numpy as np
import json
import sys
import time
from datetime import datetime


# ============================================================
# 1. SIMULATION SETUP
# ============================================================

def setup_sim(gui=False):
    """Create simulation with Panda robot."""
    mode = p.GUI if gui else p.DIRECT
    client = p.connect(mode)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    
    plane_id = p.loadURDF("plane.urdf")
    robot_id = p.loadURDF(
        "franka_panda/panda.urdf",
        basePosition=[0, 0, 0],
        useFixedBase=True,
    )
    
    home_joints = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
    for i, q in enumerate(home_joints):
        p.resetJointState(robot_id, i, q)
    
    for _ in range(100):
        p.stepSimulation()
    
    return client, robot_id, plane_id, home_joints


def get_ee_pose(robot_id, ee_link=11):
    state = p.getLinkState(robot_id, ee_link)
    return np.array(state[4]), np.array(state[5])


def reset_robot(robot_id, home_joints):
    for i, q in enumerate(home_joints):
        p.resetJointState(robot_id, i, q)
    for _ in range(50):
        p.stepSimulation()


# ============================================================
# 2. OBJECT CREATION
# ============================================================

OBJECTS = {
    "mustard_bottle": {
        "shape": p.GEOM_CYLINDER, "radius": 0.04, "height": 0.18,
        "color": [1.0, 0.85, 0.0, 1.0],
    },
    "cracker_box": {
        "shape": p.GEOM_BOX, "halfExtents": [0.18, 0.08, 0.24],
        "color": [0.9, 0.1, 0.1, 1.0],
    },
    "banana": {
        "shape": p.GEOM_CAPSULE, "radius": 0.025, "height": 0.14,
        "color": [0.95, 0.95, 0.2, 1.0],
    },
    "power_drill": {
        "shape": p.GEOM_BOX, "halfExtents": [0.10, 0.05, 0.20],
        "color": [0.1, 0.3, 0.9, 1.0],
    },
    "foam_brick": {
        "shape": p.GEOM_BOX, "halfExtents": [0.10, 0.08, 0.06],
        "color": [0.1, 0.85, 0.2, 1.0],
    },
}


def spawn_object(name, position):
    obj = OBJECTS[name]
    shape_type = obj["shape"]
    color = obj["color"]
    
    if shape_type == p.GEOM_BOX:
        he = obj["halfExtents"]
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=he)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=he, rgbaColor=color)
    elif shape_type == p.GEOM_CYLINDER:
        col = p.createCollisionShape(p.GEOM_CYLINDER, radius=obj["radius"], height=obj["height"])
        vis = p.createVisualShape(p.GEOM_CYLINDER, radius=obj["radius"], length=obj["height"], rgbaColor=color)
    elif shape_type == p.GEOM_CAPSULE:
        col = p.createCollisionShape(p.GEOM_CAPSULE, radius=obj["radius"], height=obj["height"])
        vis = p.createVisualShape(p.GEOM_CAPSULE, radius=obj["radius"], length=obj["height"], rgbaColor=color)
    
    body_id = p.createMultiBody(
        baseMass=0.3, baseCollisionShapeIndex=col,
        baseVisualShapeIndex=vis, basePosition=position,
    )
    return body_id


# ============================================================
# 3. CAMERA (fixed overhead, high enough to avoid arm occlusion)
# ============================================================

CAM_POS = [0.35, 0.0, 1.0]  # 1m above workspace
CAM_TARGET = [0.35, 0.0, 0.0]
CAM_UP = [-1, 0, 0]
IMG_W, IMG_H = 640, 480
FOV = 60.0


def capture(cam_pos=CAM_POS, cam_target=CAM_TARGET):
    view = p.computeViewMatrix(
        cameraEyePosition=cam_pos,
        cameraTargetPosition=cam_target,
        cameraUpVector=CAM_UP,
    )
    proj = p.computeProjectionMatrixFOV(
        fov=FOV, aspect=IMG_W / IMG_H, nearVal=0.01, farVal=5.0,
    )
    _, _, rgb, _, seg = p.getCameraImage(
        IMG_W, IMG_H, view, proj, renderer=p.ER_TINY_RENDERER,
    )
    rgb = np.array(rgb, dtype=np.uint8).reshape(IMG_H, IMG_W, 4)[:, :, :3]
    seg = np.array(seg, dtype=np.int32).reshape(IMG_H, IMG_W)
    return rgb, seg


def find_centroid(seg, body_id):
    """Returns (cx, cy, found)."""
    mask = (seg == body_id)
    if np.sum(mask) < 10:
        return IMG_W // 2, IMG_H // 2, False
    ys, xs = np.where(mask)
    return int(np.mean(xs)), int(np.mean(ys)), True


# ============================================================
# 4. ROBOT MOTION
# ============================================================

EE_LINK = 11
DOWN_ORN = list(p.getQuaternionFromEuler([np.pi, 0, 0]))


def move_ee(robot_id, target_pos):
    joints = p.calculateInverseKinematics(
        robot_id, EE_LINK, target_pos.tolist(), DOWN_ORN,
        maxNumIterations=100, residualThreshold=1e-5,
    )
    for i in range(7):
        p.resetJointState(robot_id, i, joints[i])
    for _ in range(50):
        p.stepSimulation()


# ============================================================
# 5. AUTO-CALIBRATION
# ============================================================

def calibrate(robot_id, obj_id, home_joints):
    """
    Measure empirical image Jacobian by moving robot in X and Y
    and observing pixel displacement.
    
    Returns J: 2x2 matrix where J @ [dx_world, dy_world] = [dpx, dpy]
    """
    step = 0.05  # 5cm displacement for better accuracy
    
    # Baseline
    reset_robot(robot_id, home_joints)
    _, seg0 = capture()
    cx0, cy0, ok0 = find_centroid(seg0, obj_id)
    if not ok0:
        print("  CALIBRATION FAILED: object not visible at baseline")
        return None
    
    ee0, _ = get_ee_pose(robot_id)
    
    # Move +X
    reset_robot(robot_id, home_joints)
    move_ee(robot_id, ee0 + np.array([step, 0, 0]))
    _, seg1 = capture()
    cx1, cy1, ok1 = find_centroid(seg1, obj_id)
    if not ok1:
        # Object occluded by arm. Try negative direction
        reset_robot(robot_id, home_joints)
        move_ee(robot_id, ee0 + np.array([-step, 0, 0]))
        _, seg1b = capture()
        cx1, cy1, ok1 = find_centroid(seg1b, obj_id)
        if ok1:
            dpx_dx = -(cx1 - cx0) / step  # Negate because we moved -X
            dpy_dx = -(cy1 - cy0) / step
        else:
            print("  CALIBRATION WARNING: X motion hides object, using fallback")
            dpx_dx = 0.0
            dpy_dx = -2750.0  # Fallback from prior measurement
    else:
        dpx_dx = (cx1 - cx0) / step
        dpy_dx = (cy1 - cy0) / step
    
    # Move +Y
    reset_robot(robot_id, home_joints)
    move_ee(robot_id, ee0 + np.array([0, step, 0]))
    _, seg2 = capture()
    cx2, cy2, ok2 = find_centroid(seg2, obj_id)
    if not ok2:
        reset_robot(robot_id, home_joints)
        move_ee(robot_id, ee0 + np.array([0, -step, 0]))
        _, seg2b = capture()
        cx2, cy2, ok2 = find_centroid(seg2b, obj_id)
        if ok2:
            dpx_dy = -(cx2 - cx0) / step
            dpy_dy = -(cy2 - cy0) / step
        else:
            print("  CALIBRATION WARNING: Y motion hides object, using fallback")
            dpx_dy = -1850.0
            dpy_dy = 0.0
    else:
        dpx_dy = (cx2 - cx0) / step
        dpy_dy = (cy2 - cy0) / step
    
    J = np.array([[dpx_dx, dpx_dy],
                  [dpy_dx, dpy_dy]])
    
    print(f"  Calibrated Jacobian:")
    print(f"    J = [[{J[0,0]:.1f}, {J[0,1]:.1f}],")
    print(f"         [{J[1,0]:.1f}, {J[1,1]:.1f}]]")
    
    # Check if Jacobian is invertible
    det = np.linalg.det(J)
    if abs(det) < 1.0:
        print(f"  WARNING: Jacobian nearly singular (det={det:.2f})")
    
    return J


# ============================================================
# 6. VISUAL SERVOING
# ============================================================

def servo(robot_id, obj_id, J_inv, home_joints,
          max_iters=80, convergence_px=40.0, gain=0.8, step_limit=0.02,
          verbose=True):
    """Visual servo using calibrated inverse Jacobian."""
    cx_target = IMG_W / 2
    cy_target = IMG_H / 2
    
    start_time = time.time()
    final_error = float("inf")
    not_visible_count = 0
    
    for it in range(max_iters):
        _, seg = capture()
        cx, cy, found = find_centroid(seg, obj_id)
        
        if not found:
            not_visible_count += 1
            if not_visible_count > 20:
                if verbose:
                    print(f"  Iter {it}: Lost object for 20+ frames, aborting")
                break
            continue
        
        not_visible_count = 0  # Reset counter when visible
        
        err_px = np.array([cx - cx_target, cy - cy_target])
        error = np.linalg.norm(err_px)
        final_error = error
        
        if verbose and it % 5 == 0:
            print(f"  Iter {it}: ({cx},{cy}) err={error:.1f}px")
        
        if error < convergence_px:
            if verbose:
                print(f"  CONVERGED iter {it}, err={error:.1f}px")
            return True, error, it, time.time() - start_time
        
        # Compute world displacement from calibrated Jacobian
        delta_xy = -gain * J_inv @ err_px
        delta = np.array([delta_xy[0], delta_xy[1], 0.0])
        
        d_norm = np.linalg.norm(delta)
        if d_norm > step_limit:
            delta = delta * (step_limit / d_norm)
        
        ee_pos, _ = get_ee_pose(robot_id)
        new_pos = ee_pos + delta
        new_pos[2] = max(new_pos[2], 0.25)
        
        move_ee(robot_id, new_pos)
    
    if verbose:
        print(f"  FAILED after {max_iters} iters, err={final_error:.1f}px")
    return False, final_error, max_iters, time.time() - start_time


# ============================================================
# 7. MAIN
# ============================================================

def main():
    gui = "--gui" in sys.argv
    trials = int(sys.argv[sys.argv.index("--trials") + 1]) if "--trials" in sys.argv else 3
    
    print("=" * 60)
    print("VisionTouch Visual Servoing")
    print("=" * 60)
    
    client, robot_id, plane_id, home_joints = setup_sim(gui=gui)
    
    # === STEP 1: Camera verification ===
    print("\n[1] Camera Verification")
    cal_obj = spawn_object("foam_brick", [0.35, 0.0, 0.05])
    for _ in range(50):
        p.stepSimulation()
    
    _, seg = capture()
    cx, cy, found = find_centroid(seg, cal_obj)
    print(f"  Seg values: {np.unique(seg)}")
    print(f"  Object ID={cal_obj}, found={found}, centroid=({cx},{cy})")
    
    if not found:
        print("  FATAL: Camera cannot see objects!")
        p.disconnect()
        return False
    print("  ✓ Camera OK")
    
    # === STEP 2: Auto-calibration ===
    print("\n[2] Auto-Calibrating Image Jacobian")
    J = calibrate(robot_id, cal_obj, home_joints)
    if J is None:
        p.disconnect()
        return False
    
    try:
        J_inv = np.linalg.inv(J)
        print(f"  J_inv = [[{J_inv[0,0]:.6f}, {J_inv[0,1]:.6f}],")
        print(f"           [{J_inv[1,0]:.6f}, {J_inv[1,1]:.6f}]]")
    except np.linalg.LinAlgError:
        print("  FATAL: Jacobian is singular!")
        p.disconnect()
        return False
    print("  ✓ Calibration OK")
    
    # === STEP 3: Quick test ===
    print("\n[3] Quick Servoing Test")
    p.removeBody(cal_obj)
    reset_robot(robot_id, home_joints)
    test_obj = spawn_object("foam_brick", [0.40, 0.05, 0.05])
    for _ in range(50):
        p.stepSimulation()
    
    ok, err, its, dur = servo(robot_id, test_obj, J_inv, home_joints,
                              max_iters=50, convergence_px=40.0, verbose=True)
    print(f"  {'✓ PASS' if ok else '✗ FAIL'}: err={err:.1f}px iters={its}")
    
    if not ok:
        print("  Quick test failed. Aborting.")
        p.disconnect()
        return False
    
    p.removeBody(test_obj)
    print("  ✓ Servoing OK\n")
    
    # === STEP 4: Full evaluation ===
    print("=" * 60)
    print(f"Evaluation: {trials} trials × {len(OBJECTS)} objects")
    print("=" * 60)
    
    all_results = []
    per_object = {}
    
    for obj_name in OBJECTS:
        print(f"\n--- {obj_name} ---")
        successes = 0
        
        for trial in range(trials):
            reset_robot(robot_id, home_joints)
            sx = np.random.uniform(0.30, 0.45)
            sy = np.random.uniform(-0.10, 0.10)
            obj_id = spawn_object(obj_name, [sx, sy, 0.05])
            for _ in range(50):
                p.stepSimulation()
            
            ok, err, its, dur = servo(robot_id, obj_id, J_inv, home_joints,
                                       max_iters=80, verbose=(trial == 0))
            
            tag = "✓" if ok else "✗"
            print(f"  Trial {trial+1}: {tag} err={err:.1f}px iters={its}")
            
            if ok:
                successes += 1
            all_results.append({
                "object": obj_name, "trial": trial + 1,
                "success": ok, "error": float(err), "iters": its,
            })
            p.removeBody(obj_id)
        
        rate = successes / trials
        per_object[obj_name] = {"successes": successes, "rate": rate}
        print(f"  → {obj_name}: {rate:.0%} ({successes}/{trials})")
    
    # Summary
    total_ok = sum(v["successes"] for v in per_object.values())
    total_n = len(OBJECTS) * trials
    overall = total_ok / total_n
    
    print(f"\n{'='*60}")
    print(f"RESULT: {overall:.0%} ({total_ok}/{total_n})")
    for name, s in per_object.items():
        t = "✓" if s["rate"] >= 0.8 else "✗"
        print(f"  {t} {name}: {s['rate']:.0%}")
    crit = "MET ✓" if overall >= 0.8 else "NOT MET ✗"
    print(f"\nAcceptance (≥80%): {crit}")
    print("=" * 60)
    
    with open("results_standalone.json", "w") as f:
        json.dump({"timestamp": datetime.now().isoformat(),
                    "overall": overall, "per_object": per_object,
                    "detailed": all_results}, f, indent=2)
    print("Saved to results_standalone.json")
    
    p.disconnect()
    return overall >= 0.8


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
