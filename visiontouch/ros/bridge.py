"""
ROS 2 ↔ PyBullet bridge for VisionTouch.

Runs as a daemon thread inside the simulation process:
  - Reads joint positions from PyBullet every ~20 ms
  - Publishes sensor_msgs/JointState  → /joint_states
  - Publishes sensor_msgs/Image       → /visiontouch/camera/image_raw
  - robot_state_publisher (separate process) converts joint_states → TF
"""

from __future__ import annotations

import threading
import time
from typing import Optional

import numpy as np
import pybullet as p


# ── lazy-import rclpy so the rest of VisionTouch works without ROS ──────────
def _try_import_ros():
    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.executors import SingleThreadedExecutor
        from sensor_msgs.msg import JointState, Image
        from std_msgs.msg import Header
        return rclpy, Node, SingleThreadedExecutor, JointState, Image, Header
    except ImportError:
        return None


class ROSBridge:
    """
    Publishes PyBullet robot state to ROS 2 topics.

    Usage::

        bridge = ROSBridge(robot_id=env.robot_id, camera=camera)
        bridge.start()          # launches daemon thread
        # ... run simulation ...
        bridge.stop()
    """

    # Joint indices and names to publish
    JOINT_INDICES = list(range(7)) + [9, 10]
    JOINT_NAMES = [
        "panda_joint1", "panda_joint2", "panda_joint3",
        "panda_joint4", "panda_joint5", "panda_joint6", "panda_joint7",
        "panda_finger_joint1", "panda_finger_joint2",
    ]

    def __init__(
        self,
        robot_id: int,
        camera=None,
        publish_hz: float = 50.0,
        camera_hz: float = 10.0,
        node_name: str = "pybullet_ros_bridge",
    ):
        """
        Args:
            robot_id:    PyBullet body ID of the Franka Panda
            camera:      WristCamera instance (optional, for image publishing)
            publish_hz:  Frequency for joint_state publishing (Hz)
            camera_hz:   Frequency for camera image publishing (Hz)
            node_name:   ROS 2 node name
        """
        self._robot_id   = robot_id
        self._camera     = camera
        self._js_period  = 1.0 / publish_hz
        self._cam_period = 1.0 / camera_hz
        self._node_name  = node_name

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._running = False

        # Attempt to import ROS 2
        ros = _try_import_ros()
        self._ros_available = ros is not None
        if ros:
            (self._rclpy, self._Node, self._Executor,
             self._JointState, self._Image, self._Header) = ros

    # ──────────────────────────────────────────────────────────────────────────
    def start(self) -> bool:
        """
        Start the bridge in a daemon thread.

        Returns:
            True if ROS 2 is available and the thread started, False otherwise.
        """
        if not self._ros_available:
            print("[ROSBridge] rclpy not found — ROS publishing disabled.")
            return False

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="ros_bridge"
        )
        self._thread.start()
        self._running = True
        print("[ROSBridge] Started — publishing to /joint_states @ "
              f"{1/self._js_period:.0f} Hz")
        return True

    def stop(self):
        """Signal the bridge thread to stop."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        self._running = False

    @property
    def running(self) -> bool:
        return self._running

    # ──────────────────────────────────────────────────────────────────────────
    def _run(self):
        """Bridge thread body."""
        rclpy = self._rclpy

        if not rclpy.ok():
            rclpy.init()

        node = rclpy.create_node(self._node_name)
        js_pub  = node.create_publisher(self._JointState, "/joint_states", 10)
        img_pub = node.create_publisher(self._Image, "/visiontouch/camera/image_raw", 1)

        executor = self._Executor()
        executor.add_node(node)

        last_js_time  = 0.0
        last_cam_time = 0.0

        while not self._stop_event.is_set():
            now = time.time()
            executor.spin_once(timeout_sec=0.0)

            # ── Joint states ───────────────────────────────────────────────
            if now - last_js_time >= self._js_period:
                last_js_time = now
                try:
                    positions = [
                        p.getJointState(self._robot_id, idx)[0]
                        for idx in self.JOINT_INDICES
                    ]
                    velocities = [
                        p.getJointState(self._robot_id, idx)[1]
                        for idx in self.JOINT_INDICES
                    ]

                    msg = self._JointState()
                    msg.header.stamp = node.get_clock().now().to_msg()
                    msg.header.frame_id = "world"
                    msg.name     = self.JOINT_NAMES
                    msg.position = positions
                    msg.velocity = velocities
                    msg.effort   = [0.0] * len(self.JOINT_INDICES)
                    js_pub.publish(msg)
                except Exception:
                    pass  # PyBullet disconnected

            # ── Camera image ───────────────────────────────────────────────
            if self._camera and now - last_cam_time >= self._cam_period:
                last_cam_time = now
                try:
                    rgb, _, _ = self._camera.capture()
                    img_msg = self._Image()
                    img_msg.header.stamp = node.get_clock().now().to_msg()
                    img_msg.header.frame_id = "panda_hand"
                    img_msg.height   = rgb.shape[0]
                    img_msg.width    = rgb.shape[1]
                    img_msg.encoding = "rgb8"
                    img_msg.step     = rgb.shape[1] * 3
                    img_msg.data     = rgb.flatten().tolist()
                    img_pub.publish(img_msg)
                except Exception:
                    pass

            time.sleep(0.001)  # yield CPU

        node.destroy_node()
        try:
            rclpy.try_shutdown()
        except Exception:
            pass

    # ──────────────────────────────────────────────────────────────────────────
    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.stop()
