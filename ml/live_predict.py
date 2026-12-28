import json
import math
import os
import subprocess
import threading
import time

from pathlib import Path

import rclpy

from rclpy.node import Node
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseArray
from experiment_interfaces.msg import TrialState

from moveit_msgs.srv import GetPositionFK
from moveit_msgs.msg import MoveItErrorCodes


ROOT = Path(__file__).resolve().parents[1]

JOINT_NAMES = [
    f"joint{i}" for i in range(1, 8)
]

SECONDS = 5.0
HZ = 20

BASE_FRAME = "link_base"
EE_LINK = "link_eef"


class LivePredictor(Node):

    def __init__(self):

        super().__init__("live_intent_predictor")

        self.in_teleop = False
        self.active = False
        self.window_closed = False
        self.pause_confirmed = False

        self.trial_id = None
        self.trial_start = None
        self.start_time = None
        self.confirm_time = None
        self.last_index = -1

        self.latest_balls = None
        self.ball_time = None
        self.frozen_balls = None

        self.samples = []

        self.fk_client = self.create_client(
            GetPositionFK,
            "/compute_fk"
        )

        if not self.fk_client.wait_for_service(
            timeout_sec=10.0
        ):
            raise RuntimeError("FK service unavailable")

        self.create_subscription(
            PoseArray,
            "/target_position",
            self.ball_callback,
            10
        )

        self.create_subscription(
            TrialState,
            "/trial_state",
            self.state_callback,
            10
        )

        self.create_subscription(
            JointState,
            "/xarm/joint_states",
            self.joint_callback,
            10
        )

        self.create_timer(
            0.01,
            self.check_window
        )

        self.get_logger().info(
            "Handoff predictor ready"
        )

    # =====================================
    # BALL POSITIONS
    # =====================================

    def ball_callback(self, msg):

        if msg.header.frame_id != BASE_FRAME:
            return

        if len(msg.poses) != 3:
            return

        balls = [
            [p.position.x, p.position.y]
            for p in msg.poses
        ]

        if not all(
            math.isfinite(v)
            for ball in balls
            for v in ball
        ):
            return

        self.latest_balls = balls
        self.ball_time = time.monotonic()

    # =====================================
    # TRIAL STATE
    # =====================================

    def state_callback(self, msg):

        if msg.state == "TELEOP":

            if self.in_teleop:
                return

            self.in_teleop = True

            if (
                self.latest_balls is None
                or self.ball_time is None
                or time.monotonic() - self.ball_time > 1.0
            ):
                self.get_logger().error(
                    "Missing or stale ball coordinates"
                )
                self.active = False
                return

            self.trial_id = msg.trial_id
            self.trial_start = time.monotonic()

            self.frozen_balls = [
                ball.copy()
                for ball in self.latest_balls
            ]

            self.samples = []
            self.start_time = None
            self.confirm_time = None
            self.last_index = -1

            self.active = True
            self.window_closed = False
            self.pause_confirmed = False

            self.get_logger().info(
                "Collecting partial trajectory"
            )

            return

        self.in_teleop = False

        if not self.active:
            return

        if msg.trial_id != self.trial_id:
            self.active = False
            return

        if msg.state == "STOPPING":

            self.window_closed = True

            self.get_logger().info(
                "Observation finished. Waiting for Servo pause."
            )

        elif msg.state == "COMPLETE":

            self.window_closed = True
            self.pause_confirmed = True
            self.confirm_time = time.monotonic()

            self.get_logger().info(
                "Servo pause acknowledged"
            )

        else:

            self.active = False

            self.get_logger().warn(
                f"Prediction cancelled: {msg.state}"
            )

    # =====================================
    # COLLECT JOINT STATES AND COMPUTE FK
    # =====================================

    def joint_callback(self, msg):

        if not self.active or self.window_closed:
            return

        joints = dict(
            zip(msg.name, msg.position)
        )

        if not all(
            name in joints for name in JOINT_NAMES
        ):
            return

        now = time.monotonic()

        if self.start_time is None:
            self.start_time = now

        elapsed = now - self.start_time

        if elapsed > SECONDS:
            self.window_closed = True
            return

        index = int(elapsed * HZ)

        if index == self.last_index:
            return

        self.last_index = index

        request = GetPositionFK.Request()

        request.header.frame_id = BASE_FRAME
        request.fk_link_names = [EE_LINK]

        request.robot_state.is_diff = True

        request.robot_state.joint_state.name = (
            JOINT_NAMES
        )

        request.robot_state.joint_state.position = [
            joints[name] for name in JOINT_NAMES
        ]

        future = self.fk_client.call_async(request)

        self.samples.append(
            (elapsed, future)
        )

    # =====================================
    # WAIT FOR STOP CONFIRMATION
    # =====================================

    def check_window(self):

        if not self.active:
            return

        if not self.pause_confirmed:

            if time.monotonic() - self.trial_start > 12.0:

                self.active = False

                self.get_logger().error(
                    "No confirmed Servo pause. Prediction cancelled."
                )

            return

        pending = any(
            not future.done()
            for _, future in self.samples
        )

        if pending:

            if time.monotonic() - self.confirm_time < 1.0:
                return

            self.active = False

            self.get_logger().error(
                "FK requests timed out"
            )

            return

        self.active = False

        timestamps = []
        positions = []

        for t, future in self.samples:

            try:
                response = future.result()

            except Exception:
                continue

            if (
                response is None
                or response.error_code.val
                != MoveItErrorCodes.SUCCESS
                or len(response.pose_stamped) != 1
            ):
                continue

            pose = response.pose_stamped[0]

            if (
                pose.header.frame_id.lstrip("/")
                != BASE_FRAME
            ):
                continue

            p = pose.pose.position

            xyz = [p.x, p.y, p.z]

            if not all(math.isfinite(v) for v in xyz):
                continue

            timestamps.append(t)
            positions.append(xyz)

        if len(timestamps) < 80:

            self.get_logger().error(
                "Insufficient trajectory samples"
            )

            return

        duration = timestamps[-1] - timestamps[0]

        self.get_logger().info(
            f"Collected {len(positions)} samples "
            f"| Duration: {duration:.3f}s"
        )

        payload = {
            "timestamps": timestamps,
            "positions": positions,
            "balls": self.frozen_balls
        }

        threading.Thread(
            target=self.run_prediction,
            args=(payload, self.trial_id),
            daemon=True
        ).start()

    # =====================================
    # RUN ML IN PYTHON 3.11 ENVIRONMENT
    # =====================================

    def run_prediction(self, payload, trial_id):

        env = os.environ.copy()

        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)

        try:

            result = subprocess.run(
                [
                    str(ROOT / ".venv/bin/python"),
                    str(ROOT / "ml/predict_intent.py")
                ],
                input=json.dumps(payload),
                text=True,
                capture_output=True,
                env=env,
                timeout=30
            )

            if result.returncode == 0:

                print(f"\nTrial: {trial_id}")
                print(result.stdout, flush=True)

            else:

                print(result.stderr, flush=True)

        except Exception as e:

            print(f"Prediction failed: {e}")


def main():

    rclpy.init()
    node = LivePredictor()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()