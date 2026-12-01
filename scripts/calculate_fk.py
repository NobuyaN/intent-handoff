
import csv
from pathlib import Path

import rclpy
from rclpy.node import Node
from moveit_msgs.srv import GetPositionFK
from moveit_msgs.msg import MoveItErrorCodes


JOINT_NAMES = [f"joint{i}" for i in range(1, 8)]
BASE_FRAME = "link_base"
EE_LINK = "link_eef"


class FKCalculator(Node):
    def __init__(self):
        super().__init__("fk_calculator")

        self.client = self.create_client(
            GetPositionFK,
            "/compute_fk"
        )

        if not self.client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError("MoveIt FK service unavailable")

    def calculate(self, joint_angles):
        # Prepare the FK request
        request = GetPositionFK.Request()

        request.header.frame_id = BASE_FRAME
        request.fk_link_names = [EE_LINK]

        # Supply recorded joint positions
        request.robot_state.is_diff = True
        request.robot_state.joint_state.name = JOINT_NAMES
        request.robot_state.joint_state.position = joint_angles

        # Ask MoveIt to calculate FK
        future = self.client.call_async(request)

        rclpy.spin_until_future_complete(
            self, future, timeout_sec=5.0
        )

        if not future.done():
            raise RuntimeError("FK request timed out")

        response = future.result()

        if (
            response is None
            or response.error_code.val != MoveItErrorCodes.SUCCESS
            or len(response.pose_stamped) != 1
        ):
            raise RuntimeError("FK calculation failed")

        pose = response.pose_stamped[0]

        if pose.header.frame_id.lstrip("/") != BASE_FRAME:
            raise RuntimeError("Unexpected FK coordinate frame")

        position = pose.pose.position

        return position.x, position.y, position.z


def main():
    rclpy.init()
    node = None

    try:
        node = FKCalculator()

        data_dir = Path.home() / "intent-handoff" / "data"

        files = [
            f for f in sorted(data_dir.glob("trial_*.csv"))
            if not f.stem.endswith("_fk")
        ]

        for file in files:
            output = file.with_name(file.stem + "_fk.csv")
            
            if output.exists():
                print(f"Skipping {file.name}: FK already calculated")
                continue

            with open(file, newline="") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                columns = reader.fieldnames

            if not rows:
                continue

            new_columns = columns + ["ee_x", "ee_y", "ee_z"]
            results = []

            for row in rows:
                joint_angles = [
                    float(row[name])
                    for name in JOINT_NAMES
                ]

                x, y, z = node.calculate(joint_angles)

                row["ee_x"] = x
                row["ee_y"] = y
                row["ee_z"] = z

                results.append(row)

            with open(output, "w", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=new_columns
                )

                writer.writeheader()
                writer.writerows(results)

            print(f"Saved: {output.name}")

    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
