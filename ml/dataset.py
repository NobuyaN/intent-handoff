
import csv
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from torch.utils.data import Dataset


# Target classes
LABELS = ("red", "green", "blue")

# Model A: 12 features
# Model B: 26 features
FEATURE_COUNTS = {"basic": 12, "full": 26}

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "splits_v2"


class IntentDataset(Dataset):
    def __init__(self, folder, seconds=3.0, mode="basic", hz=20):

        if mode not in FEATURE_COUNTS:
            raise ValueError("Mode must be 'basic' or 'full'")

        self.samples = []
        self.mode = mode

        files = sorted(Path(folder).glob("trial_*_fk.csv"))

        if not files:
            raise ValueError(f"No FK files in {folder}")

        # Fixed-length sequence: 40, 50, or 60 samples
        n = round(seconds * hz)
        if n < 3:
            raise ValueError("Sequence must have at least 3 samples")

        sample_times = np.arange(n) / hz
        dt = 1.0 / hz

        for path in files:

            with path.open(newline="") as f:
                rows = list(csv.DictReader(f))

            if not rows:
                raise ValueError(f"Empty trial: {path.name}")

            label = rows[0]["target_label"].strip().lower()

            if label not in LABELS:
                raise ValueError(f"Invalid label: {path.name}")

            if any(
                row["target_label"].strip().lower() != label
                for row in rows
            ):
                raise ValueError(f"Changing label: {path.name}")

            # Original timestamps
            t = np.array(
                [float(r["time_s"]) for r in rows],
                dtype=np.float64
            )
            t -= t[0]

            if not np.all(np.isfinite(t)):
                raise ValueError(f"Invalid timestamps: {path.name}")

            if not np.all(np.diff(t) > 0):
                raise ValueError(f"Unordered timestamps: {path.name}")

            if t[-1] < sample_times[-1]:
                raise ValueError(f"Trial too short: {path.name}")

            # Resample measurements to 20 Hz
            def sample(columns):
                values = np.column_stack([
                    [float(r[c]) for r in rows]
                    for c in columns
                ])
                if not np.all(np.isfinite(values)):
                    raise ValueError(f"Invalid values: {path.name}")

                return np.column_stack([
                    np.interp(sample_times, t, values[:, i])
                    for i in range(len(columns))
                ])

            # =====================================
            # MODEL A: 12 FEATURES
            # =====================================

            # End-effector XYZ
            ee = sample(["ee_x", "ee_y", "ee_z"])

            # Displacement from start (3)
            ee_displacement = ee - ee[0]

            # End-effector velocity (3)
            ee_velocity = np.gradient(ee, dt, axis=0)

            # Ball coordinates
            ball_xy = np.array([
                [float(rows[0]["red_x"]),
                 float(rows[0]["red_y"])],

                [float(rows[0]["green_x"]),
                 float(rows[0]["green_y"])],

                [float(rows[0]["blue_x"]),
                 float(rows[0]["blue_y"])]
            ])

            # Ball positions relative to end-effector (6)
            relative_balls = (
                ball_xy[None, :, :] - ee[:, None, :2]
            ).reshape(n, 6)

            features = [
                ee_displacement,
                ee_velocity,
                relative_balls
            ]

            # =====================================
            # MODEL B: ADD 14 FEATURES TO 26
            # =====================================

            if mode == "full":

                joint_names = [
                    f"joint{i}" for i in range(1, 8)
                ]

                # Joint angles (7)
                joints = sample(joint_names)

                # Joint velocities (7)
                joint_velocity = np.gradient(
                    joints, dt, axis=0
                )

                features.extend([
                    joints,
                    joint_velocity
                ])

            # Combine features
            x = np.concatenate(features, axis=1)
            x = torch.tensor(x, dtype=torch.float32)

            if not torch.isfinite(x).all():
                raise ValueError(f"Invalid features: {path.name}")

            y = LABELS.index(label)

            self.samples.append((x, y))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


# =====================================
# TEST DATASET PREPARATION
# =====================================

if __name__ == "__main__":

    for split in ("train", "val", "test"):
        for mode in ("basic", "full"):
            for seconds in (2.0, 2.5, 3.0, 4.0, 5.0, 6.0):

                dataset = IntentDataset(
                    DATA_DIR / split,
                    seconds=seconds,
                    mode=mode
                )

                x, y = dataset[0]

                counts = Counter(
                    LABELS[label] for _, label in dataset
                )

                print(
                    f"{split:5} | {mode:5} | "
                    f"{seconds:.1f}s | "
                    f"{len(dataset)} trials | "
                    f"shape={tuple(x.shape)} | "
                    f"labels={dict(counts)}"
                )
