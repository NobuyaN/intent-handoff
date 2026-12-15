
import random
import time
from concurrent.futures import ThreadPoolExecutor
import threading

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node

from geometry_msgs.msg import TwistStamped
from experiment_interfaces.msg import TrialState
from std_srvs.srv import SetBool, Trigger

from sensor_msgs.msg import Joy

from .reset_planner import ResetPlanner


class TrialManager(Node):
    def __init__(self, reset_planner):
        super().__init__("trial_manager")

        self.reset_planner = reset_planner

        self.worker = ThreadPoolExecutor(max_workers=1)
        self.reset_future = None
        self.servo_future = None
        self.servo_deadline = None
        self.servo_success_state = None

        self.state = "IDLE"
        self.trial_id = 0
        self.target_label = ""
        self.target_labels = ["red", "green", "blue"]
        self.selected_pose = None
        self.teleop_start_time = None
        self.auto_stop_seconds = self.declare_parameter(
            "auto_stop_seconds", 3.0
        ).value

        self.reset_confirm_event = threading.Event()
        self.awaiting_reset_confirm = False
        self.last_buttons = [0] * 11

        self.joy_sub = self.create_subscription(
            Joy,
            "/joy",
            self.joy_callback,
            10
        )

        self.servo_client = self.create_client(
            SetBool,
            "/servo_server/pause_servo"
        )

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

        self.twist_sub = self.create_subscription(
            TwistStamped,
            "/servo_server/delta_twist_cmds",
            self.twist_callback,
            10
        )

        self.state_pub = self.create_publisher(
            TrialState,
            "/trial_state",
            10
        )

        self.timer = self.create_timer(
            0.05,
            self.poll_operations
        )

        self.publish_state()
        self.get_logger().info("Trial manager initialized: IDLE")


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
            self.teleop_start_time = time.monotonic()
            self.set_state("TELEOP")


    def request_servo_pause(self, pause, success_state):
        if self.servo_future is not None:
            return False

        if not self.servo_client.service_is_ready():
            return False

        request = SetBool.Request()
        request.data = pause

        # send pause request from "pause" argument to /servo_server/pause_servo
        self.servo_future = self.servo_client.call_async(request)
        self.servo_deadline = time.monotonic() + 5.0
        self.servo_success_state = success_state

        return True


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
            True,
            confirm_execution=self.confirm_reset
        )

        response.success = True
        response.message = (
            f"Reset requested to pose {self.selected_pose}. "
            "Check the trial manager terminal to confirm execution."
        )

        return response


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
    

    def confirm_reset(self, pose_id):
        self.reset_confirm_event.clear()
        self.awaiting_reset_confirm = True

        self.get_logger().info(
            f"Review Pose {pose_id} in RViz. "
            "Press R3 to EXECUTE reset."
        )

        try:
            return self.reset_confirm_event.wait(timeout=60.0)
        finally:
            self.awaiting_reset_confirm = False


    def joy_callback(self, msg):
        if len(msg.buttons) < 11:
            return

        l3 = msg.buttons[9] and not self.last_buttons[9]
        r3 = msg.buttons[10] and not self.last_buttons[10]
        self.last_buttons = list(msg.buttons)

        if r3 and self.state == "RESETTING" and self.awaiting_reset_confirm:
            self.reset_confirm_event.set()

        elif l3 and self.state in ("IDLE", "COMPLETE", "RESET_READY"):
            self.reset_trial_callback(Trigger.Request(), Trigger.Response())

        elif r3 and self.state == "RESET_READY":
            self.start_trial_callback(Trigger.Request(), Trigger.Response())

        elif r3 and self.state in ("ARMED", "TELEOP"):
            self.stop_trial_callback(Trigger.Request(), Trigger.Response())


    def poll_operations(self):
        if self.state == "TELEOP" and self.teleop_start_time is not None:

            elapsed = time.monotonic() - self.teleop_start_time

            if self.auto_stop_seconds > 0 and elapsed >= self.auto_stop_seconds:
                self.teleop_start_time = None

                if self.request_servo_pause(True, "COMPLETE"):
                    self.get_logger().info(
                        f"3-second limit reached ({elapsed:.2f})"
                    )

                    self.set_state("STOPPING")
                else:
                    self.get_logger().error(
                        "Automatic Servo pause request failed"
                    )
                    self.set_state("ERROR")

        if (self.reset_future is not None and self.reset_future.done()):
            future = self.reset_future
            self.reset_future = None

            try:
                result = future.result()

                if result is None:
                    raise RuntimeError(
                        "Physical reset was not executed"
                    )

                self.get_logger().info(
                    f"Robot successfully reset to pose "
                    f"{self.selected_pose}"
                )

                self.set_state("RESET_READY")

            except Exception as error:
                self.get_logger().error(
                    f"Reset failed: {error}"
                )

                self.set_state("ERROR")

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


def main(args=None):
    rclpy.init(args=args)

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

        manager.worker.shutdown(wait=True)

        manager.destroy_node()
        planner.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
