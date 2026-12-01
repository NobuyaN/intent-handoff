# Intent Handoff

Intent Handoff is a ROS 2 research project that asks whether a robot's early motion reveals which target its operator is aiming for. An operator uses a joystick to move an xArm7 toward a red, green, or blue ball. The project records each trial and trains a PyTorch LSTM to predict the target color from short windows of end-effector motion.

## Project layout

| Path | Purpose |
| --- | --- |
| [`src/experiment_manager/`](src/experiment_manager/) | Launch the xArm7 experiment, reset the robot between trials, and assign a target color. |
| [`src/trajectory_generator/`](src/trajectory_generator/) | Provide teleoperation nodes and log joint angles, ball positions, and trial labels. |
| [`src/experiment_interfaces/`](src/experiment_interfaces/) | Define the shared ROS 2 trial-state message. |
| [`src/target_manager/`](src/target_manager/) | Publish generated targets and RViz markers for testing. |
| [`scripts/`](scripts/) | Add the table to MoveIt's planning scene, plan resets, and compute forward kinematics from trial logs. |
| [`ml/`](ml/) | Track colored balls with a ZED camera and train and evaluate the intent classifier. |

## Run the experiment

The hardware setup uses ROS 2 Jazzy, a built `xarm_ros2` workspace with MoveIt 2 and Servo, an xArm7, a joystick, a ZED camera, and `xterm`. Use `~/intent-handoff` as the checkout location because the launcher and logger use that path. Set the robot IP in the [experiment launch file](src/experiment_manager/launch/experiment_full.launch.py) and the [MoveIt launch file](src/experiment_manager/launch/move_group_xarm7.launch.py). Follow the [ZED calibration guide](ml/camera_ZED.md) and place the calibration for your setup at `ml/ball_calibration.json`.

Use the system Python for ROS 2. With ROS 2 and the xArm workspace sourced, run from the project root:

```bash
colcon build --symlink-install --packages-select experiment_interfaces experiment_manager target_manager trajectory_generator
source install/setup.bash
ros2 launch experiment_manager experiment_full.launch.py
```

1. From another terminal with the workspace sourced, call `ros2 service call /reset_trial std_srvs/srv/Trigger '{}'` and confirm the planned reset in the TrialManager window.
2. Once the manager reports `RESET_READY`, call `ros2 service call /start_trial std_srvs/srv/Trigger '{}'` with the joystick centered. Move toward the target color shown in the trial log.
3. Recording starts with the first joystick movement. The trial ends automatically after three seconds of teleoperation. The logger saves a CSV in `data/` when it has fresh positions for all three balls at the start of recording.

## Train and evaluate

With MoveIt's `/compute_fk` service running, use `python3 scripts/calculate_fk.py` to add end-effector positions to the recorded trials. Copy the resulting `trial_*_fk.csv` files into separate `data/train/` and `data/test/` folders, keeping each trial in one folder. Rename `ee_x`, `ee_y`, and `ee_z` to `x`, `y`, and `z` in those copies so the dataset loader can read them.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r ml/requirements.txt
python3 ml/train.py --data-dir data/train
python3 ml/evaluate.py --checkpoint checkpoints/intent_lstm.pt --data-dir data/test
```

Once the CSVs are prepared, training and evaluation run with Python and PyTorch. Evaluation reports window-level accuracy and a confusion matrix on the held-out trials.
