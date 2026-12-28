import csv
from pathlib import Path

import numpy as np

from dataset import DATA_DIR


WINDOWS = (2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
ARRIVAL_THRESHOLD = 0.03
SAMPLE_RATE = 20

files = [
    *sorted((DATA_DIR / "train").glob("*_fk.csv")),
    *sorted((DATA_DIR / "val").glob("*_fk.csv"))
]

assert len(files) == 225

results = []

for seconds in WINDOWS:

    remaining_xy = []
    remaining_xyz = []
    near_endpoint = 0

    for file in files:

        with file.open() as f:
            rows = list(csv.DictReader(f))

        t = np.array([float(r["time_s"]) for r in rows])
        t -= t[0]

        ee = np.array([
            [float(r["ee_x"]),
             float(r["ee_y"]),
             float(r["ee_z"])]
            for r in rows
        ])

        label = rows[0]["target_label"]

        target_xy = np.array([
            float(rows[0][f"{label}_x"]),
            float(rows[0][f"{label}_y"])
        ])

        # Last timestep used for prediction
        cutoff = (round(seconds * SAMPLE_RATE) - 1) / SAMPLE_RATE

        # Only use measurements available by observation deadline
        mask = t <= seconds

        observed_t = t[mask]
        observed_ee = ee[mask]

        # End-effector position at prediction timestep
        current = np.array([
            np.interp(
                cutoff,
                observed_t,
                observed_ee[:, i]
            )
            for i in range(3)
        ])

        # Final position of the recorded human trajectory
        endpoint = ee[-1]

        distance_xy = np.linalg.norm(
            target_xy - current[:2]
        )

        distance_xyz = np.linalg.norm(
            endpoint - current
        )

        remaining_xy.append(distance_xy)
        remaining_xyz.append(distance_xyz)

        distances = np.linalg.norm(
            ee[t <= cutoff] - endpoint,
            axis=1
        )

        if (
            np.any(distances <= ARRIVAL_THRESHOLD)
            or distance_xyz <= ARRIVAL_THRESHOLD
        ):
            near_endpoint += 1

    mean_xy = np.mean(remaining_xy) * 100
    mean_xyz = np.mean(remaining_xyz) * 100

    print(f"\nObservation: {seconds:.1f}s")
    print(f"Mean remaining XY:  {mean_xy:.1f} cm")
    print(f"Mean remaining XYZ: {mean_xyz:.1f} cm")
    print(f"Near endpoint: {near_endpoint}/{len(files)}")

    results.append([
        seconds,
        mean_xy,
        mean_xyz,
        near_endpoint,
        len(files)
    ])


# Save numerical results
results_dir = Path("results")
results_dir.mkdir(exist_ok=True)

output = results_dir / "remaining_distance.csv"

with output.open("w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "observation_seconds",
        "remaining_xy_cm",
        "remaining_xyz_cm",
        "near_endpoint_count",
        "total_trials"
    ])

    writer.writerows(results)

print(f"\nResults saved: {output}")