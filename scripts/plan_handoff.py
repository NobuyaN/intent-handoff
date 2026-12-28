import argparse
import math
import time

import rclpy

from rclpy.node import Node

from geometry_msgs.msg import Pose
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive

from moveit_msgs.srv import (
    GetMotionPlan,
    GetPositionFK,
    GetPlanningScene
)

from moveit_msgs.msg import (
    Constraints,
    PositionConstraint,
    OrientationConstraint,
    DisplayTrajectory,
    MoveItErrorCodes,
    PlanningSceneComponents
)


JOINT_NAMES = [
    f"joint{i}" for i in range(1, 8)
]

BASE_FRAME = "link_base"
EE_LINK = "link_eef"


class HandoffPlanner(Node):

    def __init__(self):

        super().__init__("handoff_planner")

        self.plan_client = self.create_client(
            GetMotionPlan,
            "/plan_kinematic_path"
        )

        self.fk_client = self.create_client(
            GetPositionFK,
            "/compute_fk"
        )

        self.scene_client = self.create_client(
            GetPlanningScene,
            "/get_planning_scene"
        )

        self.display_pub = self.create_publisher(
            DisplayTrajectory,
            "/display_planned_path",
            10
        )

        self.joints = None

        self.create_subscription(
            JointState,
            "/xarm/joint_states",
            self.joint_callback,
            10
        )

    def joint_callback(self, msg):

        positions = dict(
            zip(msg.name, msg.position)
        )

        if all(
            name in positions for name in JOINT_NAMES
        ):

            joints = [
                positions[name]
                for name in JOINT_NAMES
            ]

            if all(math.isfinite(v) for v in joints):
                self.joints = joints

    def call_service(
        self, client, request, timeout=10.0
    ):

        if not client.wait_for_service(
            timeout_sec=5.0
        ):
            raise RuntimeError("Service unavailable")

        future = client.call_async(request)

        rclpy.spin_until_future_complete(
            self,
            future,
            timeout_sec=timeout
        )

        if not future.done():
            raise RuntimeError("Service request timed out")

        return future.result()

    # =====================================
    # CHECK TABLE COLLISION OBJECT
    # =====================================

    def check_table(self):

        request = GetPlanningScene.Request()

        request.components.components = (
            PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        )

        response = self.call_service(
            self.scene_client,
            request
        )

        tables = [
            obj
            for obj in response.scene.world.collision_objects
            if obj.id == "experiment_table"
        ]

        if len(tables) != 1:
            raise RuntimeError(
                "Table collision object missing"
            )

        table = tables[0]

        if not table.primitives:
            raise RuntimeError(
                "Table geometry missing"
            )

        dimensions = table.primitives[0].dimensions

        expected = [1.80, 0.76, 0.04]

        if len(dimensions) != 3 or any(
            abs(a - b) > 0.005
            for a, b in zip(dimensions, expected)
        ):
            raise RuntimeError(
                "Unexpected table dimensions"
            )

        print("Table collision object found")

    # =====================================
    # GET ACTUAL ROBOT POSITION
    # =====================================

    def get_current_pose(self):

        deadline = time.monotonic() + 5.0

        while self.joints is None:

            if time.monotonic() > deadline:
                raise RuntimeError("No joint states")

            rclpy.spin_once(
                self,
                timeout_sec=0.1
            )

        joints = self.joints.copy()

        request = GetPositionFK.Request()

        request.header.frame_id = BASE_FRAME
        request.fk_link_names = [EE_LINK]

        request.robot_state.is_diff = True

        request.robot_state.joint_state.name = (
            JOINT_NAMES
        )

        request.robot_state.joint_state.position = (
            joints
        )

        response = self.call_service(
            self.fk_client,
            request
        )

        if (
            response.error_code.val
            != MoveItErrorCodes.SUCCESS
            or len(response.pose_stamped) != 1
        ):
            raise RuntimeError("FK failed")

        stamped_pose = response.pose_stamped[0]

        if stamped_pose.header.frame_id.lstrip("/") != BASE_FRAME:
            raise RuntimeError("Unexpected FK frame")

        return joints, stamped_pose.pose

    # =====================================
    # PLAN HANDOFF
    # =====================================

    def plan(self, x, y):

        if not all(math.isfinite(v) for v in (x, y)):
            raise ValueError("Invalid target coordinates")

        if not (
            -0.065 <= x <= 1.735
            and -0.38 <= y <= 0.38
        ):
            raise ValueError("Target outside table")

        self.check_table()

        joints, current_pose = self.get_current_pose()

        # Maintain current height for initial hover test
        z = current_pose.position.z

        target = Pose()

        target.position.x = x
        target.position.y = y
        target.position.z = z

        target.orientation = current_pose.orientation

        print("\nHANDOFF PLANNING")
        print(f"Target X: {x:.3f} m")
        print(f"Target Y: {y:.3f} m")
        print(f"Target Z: {z:.3f} m")

        request = GetMotionPlan.Request()
        plan = request.motion_plan_request

        plan.group_name = "xarm7"

        plan.start_state.is_diff = True
        plan.start_state.joint_state.name = JOINT_NAMES
        plan.start_state.joint_state.position = joints

        plan.num_planning_attempts = 5
        plan.allowed_planning_time = 5.0

        plan.max_velocity_scaling_factor = 0.1
        plan.max_acceleration_scaling_factor = 0.1

        # Position constraint
        position = PositionConstraint()

        position.header.frame_id = BASE_FRAME
        position.link_name = EE_LINK

        sphere = SolidPrimitive()
        sphere.type = SolidPrimitive.SPHERE
        sphere.dimensions = [0.008]

        region_pose = Pose()

        region_pose.position = target.position
        region_pose.orientation.w = 1.0

        position.constraint_region.primitives.append(
            sphere
        )

        position.constraint_region.primitive_poses.append(
            region_pose
        )

        position.weight = 1.0

        # Orientation constraint
        orientation = OrientationConstraint()

        orientation.header.frame_id = BASE_FRAME
        orientation.link_name = EE_LINK

        orientation.orientation = target.orientation

        orientation.absolute_x_axis_tolerance = 0.10
        orientation.absolute_y_axis_tolerance = 0.10
        orientation.absolute_z_axis_tolerance = 0.10

        orientation.weight = 1.0

        goal = Constraints()

        goal.position_constraints.append(position)
        goal.orientation_constraints.append(orientation)

        plan.goal_constraints = [goal]

        print("Planning trajectory...")

        response = self.call_service(
            self.plan_client,
            request,
            timeout=35.0
        )

        result = response.motion_plan_response

        if (
            result.error_code.val
            != MoveItErrorCodes.SUCCESS
        ):
            raise RuntimeError(
                f"Planning failed: {result.error_code.val}"
            )

        if not result.trajectory.joint_trajectory.points:
            raise RuntimeError("Empty trajectory")

        # Display trajectory in RViz
        display = DisplayTrajectory()

        display.trajectory_start = result.trajectory_start

        display.trajectory.append(
            result.trajectory
        )

        self.display_pub.publish(display)

        time.sleep(2.0)

        print("Planning successful")
        print("Trajectory displayed in RViz")
        print("No physical movement executed")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--x", type=float, required=True
    )

    parser.add_argument(
        "--y", type=float, required=True
    )

    args = parser.parse_args()

    rclpy.init()

    node = HandoffPlanner()

    try:
        node.plan(args.x, args.y)

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()