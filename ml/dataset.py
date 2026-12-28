import csv
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


# ==========================================
# DATASET SETTINGS
# ==========================================

LABELS = (
    "red",
    "green",
    "blue"
)

FEATURE_COUNTS = {
    "basic": 12,
    "full": 26
}

DATA_DIR = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "splits_v2"
)


class IntentDataset(Dataset):

    def __init__(
        self,
        folder,
        seconds=3.0,
        mode="basic",
        hz=20
    ):

        if mode not in FEATURE_COUNTS:
            raise ValueError(
                "Mode must be 'basic' or 'full'"
            )

        if seconds <= 0 or hz <= 0:
            raise ValueError(
                "seconds and hz must be positive"
            )

        self.samples = []
        self.mode = mode

        files = sorted(
            Path(folder).glob("trial_*_fk.csv")
        )

        if not files:
            raise ValueError(
                f"No FK files in {folder}"
            )

        # For example:
        # 5 seconds at 20 Hz = 100 samples.
        n = round(seconds * hz)

        if n < 3:
            raise ValueError(
                "Sequence must have at least 3 samples"
            )

        # For 5 seconds at 20 Hz:
        # 0.00, 0.05, ..., 4.95 seconds.
        sample_times = np.arange(n) / hz
        dt = 1.0 / hz

        for path in files:

            with path.open(
                newline="",
                encoding="utf-8"
            ) as file:

                rows = list(
                    csv.DictReader(file)
                )

            if not rows:
                raise ValueError(
                    f"Empty trial: {path.name}"
                )

            # ==================================
            # LABEL
            # ==================================

            label = (
                rows[0]["target_label"]
                .strip()
                .lower()
            )

            if label not in LABELS:
                raise ValueError(
                    f"Invalid label: {path.name}"
                )

            if any(
                row["target_label"].strip().lower() != label
                for row in rows
            ):
                raise ValueError(
                    f"Changing label: {path.name}"
                )

            # ==================================
            # TIMESTAMPS
            # ==================================

            timestamps = np.array(
                [
                    float(row["time_s"])
                    for row in rows
                ],
                dtype=np.float64
            )

            if not np.all(
                np.isfinite(timestamps)
            ):
                raise ValueError(
                    f"Invalid timestamps: {path.name}"
                )

            # Time zero is the first recorded sample.
            timestamps -= timestamps[0]

            if not np.all(
                np.diff(timestamps) > 0
            ):
                raise ValueError(
                    f"Unordered timestamps: {path.name}"
                )

            # Confirm the original recording extends
            # through the requested observation window.
            if timestamps[-1] < seconds:
                raise ValueError(
                    f"Trial shorter than {seconds:.1f}s: "
                    f"{path.name}"
                )

            # ==================================
            # STRICT OBSERVATION CUTOFF
            # ==================================

            # Keep only measurements at or before
            # the requested handoff time.
            observed_mask = timestamps <= seconds

            observed_times = timestamps[
                observed_mask
            ]

            if len(observed_times) < 2:
                raise ValueError(
                    f"Not enough measurements before "
                    f"{seconds:.1f}s: {path.name}"
                )

            # ==================================
            # RESAMPLING HELPER
            # ==================================

            def sample(columns):
                """
                Resample recorded measurements at 20 Hz.

                Only measurements at or before the
                handoff time are available here.

                If the final desired sample occurs after
                the last available measurement, np.interp
                holds that last value.
                """

                values = np.column_stack([
                    [
                        float(row[column])
                        for row in rows
                    ]
                    for column in columns
                ])

                if not np.all(
                    np.isfinite(values)
                ):
                    raise ValueError(
                        f"Invalid values in {path.name}"
                    )

                observed_values = values[
                    observed_mask
                ]

                return np.column_stack([
                    np.interp(
                        sample_times,
                        observed_times,
                        observed_values[:, index]
                    )
                    for index in range(
                        len(columns)
                    )
                ])

            # ==================================
            # MODEL A: END-EFFECTOR FEATURES
            # ==================================

            # End-effector position in robot coordinates.
            ee = sample([
                "ee_x",
                "ee_y",
                "ee_z"
            ])

            # XYZ displacement relative to the start.
            ee_displacement = ee - ee[0]

            # XYZ velocity calculated from the
            # resampled positions.
            ee_velocity = np.gradient(
                ee,
                dt,
                axis=0
            )

            # Frozen ball positions from the first row.
            ball_xy = np.array([
                [
                    float(rows[0]["red_x"]),
                    float(rows[0]["red_y"])
                ],
                [
                    float(rows[0]["green_x"]),
                    float(rows[0]["green_y"])
                ],
                [
                    float(rows[0]["blue_x"]),
                    float(rows[0]["blue_y"])
                ]
            ])

            if not np.isfinite(ball_xy).all():
                raise ValueError(
                    f"Invalid ball positions: {path.name}"
                )

            # Each ball's XY position relative to the
            # end effector at each timestep.
            relative_balls = (
                ball_xy[None, :, :]
                - ee[:, None, :2]
            ).reshape(n, 6)

            features = [
                ee_displacement,
                ee_velocity,
                relative_balls
            ]

            # ==================================
            # MODEL B: JOINT FEATURES
            # ==================================

            if mode == "full":

                joint_names = [
                    f"joint{i}"
                    for i in range(1, 8)
                ]

                # Seven joint angles.
                joints = sample(
                    joint_names
                )

                # Seven joint velocities calculated
                # from the resampled joint positions.
                joint_velocity = np.gradient(
                    joints,
                    dt,
                    axis=0
                )

                features.extend([
                    joints,
                    joint_velocity
                ])

            # ==================================
            # COMBINE FEATURES
            # ==================================

            x = np.concatenate(
                features,
                axis=1
            )

            if x.shape != (
                n,
                FEATURE_COUNTS[mode]
            ):
                raise ValueError(
                    f"Unexpected feature shape "
                    f"{x.shape}: {path.name}"
                )

            x = torch.tensor(
                x,
                dtype=torch.float32
            )

            if not torch.isfinite(x).all():
                raise ValueError(
                    f"Invalid features: {path.name}"
                )

            y = LABELS.index(label)

            self.samples.append((x, y))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


# ==========================================
# DEVELOPMENT DATASET CHECK
# ==========================================

if __name__ == "__main__":

    windows = (
        2.0,
        2.5,
        3.0,
        4.0,
        5.0,
        6.0
    )

    # Keep the final test set untouched for now.
    for split in ("train", "val"):

        for mode in ("basic", "full"):

            for seconds in windows:

                dataset = IntentDataset(
                    DATA_DIR / split,
                    seconds=seconds,
                    mode=mode
                )

                x, y = dataset[0]

                counts = Counter(
                    LABELS[label]
                    for _, label in dataset
                )

                print(
                    f"{split:5} | "
                    f"{mode:5} | "
                    f"{seconds:.1f}s | "
                    f"{len(dataset)} trials | "
                    f"shape={tuple(x.shape)} | "
                    f"labels={dict(counts)}"
                )

    print(
        "\nDevelopment dataset check complete."
    )

    print(
        "Final test set was not loaded."
    )