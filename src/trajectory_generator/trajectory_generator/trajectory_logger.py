
import csv
import time
from datetime import datetime
from pathlib import Path

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from experiment_interfaces.msg import TrialState
from geometry_msgs.msg import PoseArray, TwistStamped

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

        self.latest_velocity = None
        self.velocity_received_time = None

        self.last_sample_index = -1

        self.velocity_sub = self.create_subscription(
            TwistStamped,
            "/servo_server/delta_twist_cmds",
            self.velocity_callback,
            10
        )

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
            "/xarm/joint_states",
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
        self.last_sample_index = -1        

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
            "cmd_vx", "cmd_vy", "cmd_vz",
            "cmd_wx", "cmd_wy", "cmd_wz",
            "cmd_age_s",
            "cmd_fresh",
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

        # Record at most one sample every 0.05 seconds (20 Hz)
        sample_index = int(elapsed_time / 0.05)

        if sample_index == self.last_sample_index:
            return

        self.last_sample_index = sample_index

        # Get 7 joint angles in the correct order
        joint_angles = [
            positions[name]
            for name in JOINT_NAMES
        ]

        # Get latest Cartesian velocity and check freshness
        if (
            self.latest_velocity is not None
            and self.velocity_received_time is not None
        ):
            velocity = self.latest_velocity
            age = time.monotonic() - self.velocity_received_time
            fresh = int(age <= 0.2)
        else:
            velocity = [float("nan")] * 6
            age = float("nan")
            fresh = 0

        # Save one CSV row
        self.writer.writerow([
            elapsed_time,
            *joint_angles,
            *self.frozen_targets,
            *velocity,
            age,
            fresh,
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

    
    def velocity_callback(self, msg):
        self.latest_velocity = (
            msg.twist.linear.x,
            msg.twist.linear.y,
            msg.twist.linear.z,
            msg.twist.angular.x,
            msg.twist.angular.y,
            msg.twist.angular.z
        )

        self.velocity_received_time = time.monotonic()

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
