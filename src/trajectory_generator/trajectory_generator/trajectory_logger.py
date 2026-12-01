
import csv
import time
from datetime import datetime
from pathlib import Path

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from experiment_interfaces.msg import TrialState
from geometry_msgs.msg import PoseArray

import math


JOINT_NAMES = [f"joint{i}" for i in range(1, 8)]

BALL_COLUMNS = [
    "red_x", "red_y",
    "green_x", "green_y",
    "blue_x", "blue_y"
]


class TrajectoryLogger(Node):
    def __init__(self):
        super().__init__("trajectory_logger")

        self.is_recording = False
        self.file = None
        self.writer = None
        self.start_time = None
        self.sample_count = 0

        self.latest_targets = None
        self.target_received_time = None
        self.frozen_targets = None

        # Listen for experiment state changes
        self.trial_sub = self.create_subscription(
            TrialState,
            "/trial_state",
            self.state_callback,
            10
        )

        # Record actual xArm7 joint positions
        self.joint_sub = self.create_subscription(
            JointState,
            "/joint_states",
            self.joint_callback,
            10
        )

        self.target_sub = self.create_subscription(
            PoseArray,
            "/target_position",
            self.target_callback,
            10
        )

        self.get_logger().info("xArm7 trajectory logger initialized")

    def start_new_csv(self, trial_id, target_label):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        data_dir = Path.home() / "intent-handoff" / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        filename = f"trial_{trial_id:03d}_{target_label}_{timestamp}.csv"
        file_path = data_dir / filename

        self.file = open(
            file_path,
            "w",
            newline="",
            encoding="utf-8"
        )

        self.writer = csv.writer(self.file)

        self.writer.writerow([
            "time_s",
            *JOINT_NAMES,
            *BALL_COLUMNS,
            "target_label"
        ])

        self.target_label = target_label

        self.start_time = time.monotonic()
        self.sample_count = 0
        self.is_recording = True

        self.get_logger().info(f"Recording started: {file_path}")

    def stop_recording(self):
        self.is_recording = False
        self.frozen_targets = None

        if self.file is not None:
            self.file.close()
            self.file = None
            self.writer = None

        self.get_logger().info(
            f"Recording stopped. Saved {self.sample_count} samples"
        )

    def state_callback(self, msg):
        if msg.state == "TELEOP" and not self.is_recording:

            # Check whether ball positions are available and fresh
            if (
                self.latest_targets is None
                or self.target_received_time is None
                or time.monotonic() - self.target_received_time > 1.0
            ):
                self.get_logger().error("Missing or stale ball positions. Recording skipped.")
                return

            # Freeze the ball positions for this trial
            self.frozen_targets = self.latest_targets

            # Start recording
            self.start_new_csv(msg.trial_id, msg.target_label)

        elif msg.state != "TELEOP" and self.is_recording:
            self.stop_recording()

    def joint_callback(self, msg):
        if not self.is_recording:
            return

        # Match joint values by name, not message order
        positions = dict(zip(msg.name, msg.position))

        if not all(name in positions for name in JOINT_NAMES):
            return

        elapsed_time = time.monotonic() - self.start_time

        joint_angles = [
            positions[name]
            for name in JOINT_NAMES
        ]

        self.writer.writerow([
            elapsed_time,
            *joint_angles,
            *self.frozen_targets,
            self.target_label
        ])

        self.sample_count += 1
        self.file.flush()


    def target_callback(self, msg):
        if msg.header.frame_id != "link_base":
            return

        if len(msg.poses) != 3:
            return

        coordinates = []

        for pose in msg.poses:
            x = float(pose.position.x)
            y = float(pose.position.y)

            if not math.isfinite(x) or not math.isfinite(y):
                return

            coordinates.extend([x, y])

        self.latest_targets = tuple(coordinates)
        self.target_received_time = time.monotonic()


def main(args=None):
    rclpy.init(args=args)
    node = TrajectoryLogger()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        if node.is_recording:
            node.stop_recording()

        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
