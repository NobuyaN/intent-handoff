
import random
import time
from concurrent.futures import ThreadPoolExecutor

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node

from geometry_msgs.msg import TwistStamped
from experiment_interfaces.msg import TrialState
from std_srvs.srv import SetBool, Trigger

from .reset_planner import ResetPlanner


class TrialManager(Node):
    def __init__(self, reset_planner):
        super().__init__("trial_manager")

        self.reset_planner = reset_planner

        # Run reset separately so ROS service callbacks remain responsive
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.reset_future = None
        self.servo_future = None
        self.servo_deadline = None
        self.servo_success_state = None

        # Experiment information
        self.state = "IDLE"
        self.trial_id = 0
        self.target_label = ""
        self.target_labels = ["red", "green", "blue"]
        self.selected_pose = None

        # Servo pause/resume
        self.servo_client = self.create_client(
            SetBool,
            "/servo_server/pause_servo"
        )

        # Experiment services
        self.start_service = self.create_service(
            Trigger,
            "/start_trial",
            self.start_trial_callback
        )

        self.stop_service = self.create_service(
            Trigger,
            "/stop_trial",
            self.stop_trial_callback
        )

        self.reset_service = self.create_service(
            Trigger,
            "/reset_trial",
            self.reset_trial_callback
        )

        # Detect operator movement
        self.twist_sub = self.create_subscription(
            TwistStamped,
            "/teleop_twist",
            self.twist_callback,
            10
        )

        # Publish experiment state
        self.state_pub = self.create_publisher(
            TrialState,
            "/trial_state",
            10
        )

        # Monitor asynchronous operations
        self.timer = self.create_timer(
            0.2,
            self.poll_operations
        )

        self.publish_state()
        self.get_logger().info("Trial manager initialized: IDLE")

    # --------------------------------------------------
    # State management
    # --------------------------------------------------

    def publish_state(self):
        msg = TrialState()
        msg.state = self.state
        msg.trial_id = self.trial_id
        msg.target_label = self.target_label

        self.state_pub.publish(msg)

    def set_state(self, new_state):
        self.state = new_state
        self.publish_state()
        self.get_logger().info(f"State: {new_state}")

    # --------------------------------------------------
    # Detect teleoperation
    # --------------------------------------------------

    def twist_callback(self, msg):
        twist = msg.twist

        moving = any(
            abs(value) > 0.005
            for value in (
                twist.linear.x,
                twist.linear.y,
                twist.linear.z,
                twist.angular.x,
                twist.angular.y,
                twist.angular.z
            )
        )

        if self.state == "ARMED" and moving:
            self.set_state("TELEOP")

    # --------------------------------------------------
    # Servo control
    # --------------------------------------------------

    def request_servo_pause(self, pause, success_state):
        if self.servo_future is not None:
            return False

        if not self.servo_client.service_is_ready():
            return False

        request = SetBool.Request()
        request.data = pause

        self.servo_future = self.servo_client.call_async(request)
        self.servo_deadline = time.monotonic() + 5.0
        self.servo_success_state = success_state

        return True

    # --------------------------------------------------
    # Reset robot
    # --------------------------------------------------

    def reset_trial_callback(self, request, response):
        if self.state not in ("IDLE", "COMPLETE", "RESET_READY"):
            response.success = False
            response.message = (
                f"Cannot reset from state: {self.state}"
            )
            return response

        if self.reset_future is not None or self.servo_future is not None:
            response.success = False
            response.message = "Another operation is in progress"
            return response

        # Randomly choose starting position 1, 2, or 3
        self.selected_pose = random.randint(1, 3)

        self.get_logger().info(
            f"Resetting to starting position {self.selected_pose}"
        )

        self.set_state("RESETTING")

        # ResetPlanner:
        # 1. Pauses Servo
        # 2. Checks planning scene
        # 3. Plans trajectory
        # 4. Requests manual execution confirmation
        # 5. Executes physical reset
        # 6. Verifies final joint positions
        self.reset_future = self.worker.submit(
            self.reset_planner.reset,
            self.selected_pose,
            True
        )

        response.success = True
        response.message = (
            f"Reset requested to pose {self.selected_pose}. "
            "Check the trial manager terminal to confirm execution."
        )

        return response

    # --------------------------------------------------
    # Start trial
    # --------------------------------------------------

    def start_trial_callback(self, request, response):
        if self.state != "RESET_READY":
            response.success = False
            response.message = (
                f"Cannot start trial from state: {self.state}"
            )
            return response

        # The operator must ensure the joystick is neutral
        # before Servo is resumed.
        if not self.request_servo_pause(False, "ARMED"):
            response.success = False
            response.message = "Servo unavailable or busy"
            return response

        self.set_state("RESUMING")

        response.success = True
        response.message = (
            "Servo resume requested. "
            "Trial will arm after acknowledgment."
        )

        return response

    # --------------------------------------------------
    # Stop trial
    # --------------------------------------------------

    def stop_trial_callback(self, request, response):
        if self.state not in ("ARMED", "TELEOP"):
            response.success = False
            response.message = (
                f"Cannot stop trial from state: {self.state}"
            )
            return response

        if not self.request_servo_pause(True, "COMPLETE"):
            response.success = False
            response.message = "Servo unavailable or busy"
            return response

        self.set_state("STOPPING")

        response.success = True
        response.message = (
            "Servo pause requested. "
            "Trial will complete after acknowledgment."
        )

        return response

    # --------------------------------------------------
    # Monitor reset and Servo operations
    # --------------------------------------------------

    def poll_operations(self):

        # Check whether physical reset finished
        if (
            self.reset_future is not None
            and self.reset_future.done()
        ):
            future = self.reset_future
            self.reset_future = None

            try:
                result = future.result()

                if result is None:
                    raise RuntimeError(
                        "Physical reset was not executed"
                    )

                # ResetPlanner already verifies final joint angles
                self.get_logger().info(
                    f"Robot successfully reset to pose "
                    f"{self.selected_pose}"
                )

                # Servo remains paused after reset
                self.set_state("RESET_READY")

            except Exception as error:
                self.get_logger().error(
                    f"Reset failed: {error}"
                )

                # Do not automatically resume Servo
                self.set_state("ERROR")

        # Check Servo operation
        if self.servo_future is None:
            return

        if self.servo_future.done():
            future = self.servo_future
            next_state = self.servo_success_state

            self.servo_future = None
            self.servo_deadline = None
            self.servo_success_state = None

            try:
                result = future.result()

                if not result.success:
                    raise RuntimeError(result.message)

                if next_state == "ARMED":
                    # Begin a new trial
                    self.trial_id += 1

                    self.target_label = random.choice(
                        self.target_labels
                    )

                    self.get_logger().info(
                        f"Trial {self.trial_id} | "
                        f"Target: {self.target_label}"
                    )

                self.set_state(next_state)

            except Exception as error:
                self.get_logger().error(
                    f"Servo operation failed: {error}"
                )
                self.set_state("ERROR")

        elif time.monotonic() > self.servo_deadline:
            self.servo_future = None
            self.servo_deadline = None
            self.servo_success_state = None

            self.get_logger().error(
                "Servo request timed out; Servo status unknown"
            )

            self.set_state("ERROR")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main(args=None):
    rclpy.init(args=args)

    # Separate ROS nodes:
    # ResetPlanner spins itself in the worker thread.
    # TrialManager is handled by its own executor.
    planner = ResetPlanner()
    manager = TrialManager(planner)

    executor = SingleThreadedExecutor()
    executor.add_node(manager)

    try:
        executor.spin()

    except KeyboardInterrupt:
        pass

    finally:
        executor.shutdown()

        # Do not destroy planner while reset is running.
        # If execution is active, this may block until the
        # operation or its confirmation finishes.
        manager.worker.shutdown(wait=True)

        manager.destroy_node()
        planner.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
