import csv
import numpy as np

from dataset import DATA_DIR


WINDOWS = (2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
ARRIVAL_THRESHOLD = 0.03  # 3 cm

files = [
    *sorted((DATA_DIR / "train").glob("*_fk.csv")),
    *sorted((DATA_DIR / "val").glob("*_fk.csv"))
]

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
            [float(r["ee_x"]), float(r["ee_y"]), float(r["ee_z"])]
            for r in rows
        ])

        label = rows[0]["target_label"]

        target_xy = np.array([
            float(rows[0][f"{label}_x"]),
            float(rows[0][f"{label}_y"])
        ])

        # Match the last timestep used for prediction
        cutoff = (round(seconds * 20) - 1) / 20

        # End-effector position at cutoff
        current = np.array([
            np.interp(cutoff, t, ee[:, i])
            for i in range(3)
        ])

        # Final recorded end-effector position
        endpoint = ee[-1]

        # Horizontal distance to intended ball
        distance_xy = np.linalg.norm(target_xy - current[:2])

        # 3D distance to final recorded position
        distance_xyz = np.linalg.norm(endpoint - current)

        remaining_xy.append(distance_xy)
        remaining_xyz.append(distance_xyz)

        # Check whether the arm entered the endpoint region
        # at or before the observation cutoff
        distances = np.linalg.norm(ee[t <= cutoff] - endpoint, axis=1)

        if np.any(distances <= ARRIVAL_THRESHOLD) or distance_xyz <= ARRIVAL_THRESHOLD:
            near_endpoint += 1

    print(f"\nObservation: {seconds:.1f}s")
    print(f"Mean remaining XY:  {np.mean(remaining_xy)*100:.1f} cm")
    print(f"Mean remaining XYZ: {np.mean(remaining_xyz)*100:.1f} cm")
    print(f"Near endpoint: {near_endpoint}/{len(files)}")