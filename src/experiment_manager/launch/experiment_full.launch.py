
from pathlib import Path

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, ExecuteProcess
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():

    repo = Path.home() / "intent-handoff"

    # 1. Start xArm7 + MoveIt Servo
    servo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            str(Path(get_package_share_directory("xarm_moveit_servo"))
                / "launch" / "xarm_moveit_servo_realmove.launch.py")
        ),
        launch_arguments={
            "robot_ip": "192.168.1.211",
            "dof": "7",
            "joystick_type": "1"
        }.items()
    )

    # 2. Start MoveIt planning server
    moveit = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            str(Path(get_package_share_directory("experiment_manager"))
                / "launch" / "move_group_xarm7.launch.py")
        )
    )

    # 3. Prepare Servo, controller, and collision table
    setup_commands = f"""
        set -ex

        until ros2 service list | grep -qx /servo_server/pause_servo; do sleep 1; done
        ros2 service call /servo_server/pause_servo std_srvs/srv/SetBool '{{data: true}}'

        ros2 param set /servo_server moveit_servo.scale.linear 0.08

        until ros2 service list | grep -qx /controller_manager/list_controllers; do sleep 1; done

        if ! ros2 control list_controllers | grep -q 'xarm7_traj_controller.*active'; then
            ros2 control switch_controllers --activate xarm7_traj_controller --strict
        fi

        until ros2 service list | grep -qx /apply_planning_scene; do sleep 1; done

        python3 "{repo}/scripts/add_table.py"
    """

    setup = ExecuteProcess(
        cmd=["bash", "-c", setup_commands],
        output="screen"
    )

    # 4. Record joint angles and ball positions
    logger = Node(
        package="trajectory_generator",
        executable="trajectory_logger",
        output="screen"
    )

    # 5. Start ZED camera
    camera = ExecuteProcess(
        cmd=[
            "python3", str(repo / "ml/camera_ZED.py"),
            "--camera-index", "4",
            "--calibration", str(repo / "ml/ball_calibration.json"),
            "--zoom", "1"
        ],
        output="screen"
    )

    # 6. Start TrialManager in a separate terminal
    trial_manager = ExecuteProcess(
        cmd=[
            "xterm", "-fa", "Monospace", "-fs", "18",
            "-T", "TrialManager",
            "-e", "ros2", "run",
            "experiment_manager", "trial_manager",
            "--ros-args", "-p", "auto_stop_seconds:=0.0"
        ],
        output="screen"
    )

    return LaunchDescription([
        servo,
        moveit,
        setup,
        logger,
        camera,
        trial_manager
    ])
