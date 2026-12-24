import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.lines import Line2D
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import ConcatDataset

from dataset import IntentDataset, DATA_DIR, LABELS
from classical_baseline import extract_features
from cv_baselines import make_models


# ==========================================
# SETTINGS
# ==========================================

SECONDS = 5.0
MODE = "basic"
SAMPLE_RATE = 20

ANGLE_THRESHOLD = 15.0

# Positions in your six-plot XY figure:
#
#   1  2  3
#   4  5  6
#
# Python uses zero-based indexing:
# 2 = top-right
# 5 = bottom-right
SELECTED_POSITIONS = (2, 5)

# Table surface in link_base coordinates.
# Your robot base is level with the tabletop.
TABLE_Z_IN_BASE = 0.0

OUTPUT_DIR = (
    Path(__file__).resolve().parents[1] / "plots"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

COLORS = {
    "red": "#D62728",
    "green": "#2CA02C",
    "blue": "#1F77B4"
}


# ==========================================
# LOAD DEVELOPMENT TRIALS
# ==========================================

train_data = IntentDataset(
    DATA_DIR / "train",
    seconds=SECONDS,
    mode=MODE
)

val_data = IntentDataset(
    DATA_DIR / "val",
    seconds=SECONDS,
    mode=MODE
)

dataset = ConcatDataset([
    train_data,
    val_data
])

# IntentDataset loads files in sorted order.
files = (
    sorted(
        (DATA_DIR / "train").glob("trial_*_fk.csv")
    )
    + sorted(
        (DATA_DIR / "val").glob("trial_*_fk.csv")
    )
)

if len(files) != len(dataset):
    raise ValueError(
        "Filename count does not match dataset size."
    )


# ==========================================
# GENERATE OUT-OF-FOLD PREDICTIONS
# ==========================================

X, y = extract_features(
    dataset,
    MODE
)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

predictions = np.full(
    len(y),
    -1,
    dtype=int
)

for train_idx, evaluation_idx in cv.split(X, y):

    # A fresh Random Forest is trained for each fold.
    model = make_models()["Random Forest"]

    model.fit(
        X[train_idx],
        y[train_idx]
    )

    predictions[evaluation_idx] = model.predict(
        X[evaluation_idx]
    )

if np.any(predictions == -1):
    raise RuntimeError(
        "Some trials did not receive a prediction."
    )


# ==========================================
# FIND ALIGNED TARGETS
# ==========================================

def smallest_target_angle(sequence, actual):
    """
    Find the smallest angle between the actual target
    and either of the other balls, measured from the
    starting end-effector position.
    """

    balls = (
        sequence[0, 6:12]
        .numpy()
        .reshape(3, 2)
    )

    lengths = np.linalg.norm(
        balls,
        axis=1
    )

    if np.any(lengths < 1e-8):
        return None

    directions = balls / lengths[:, None]

    target_direction = directions[actual]

    angles = []

    for index, direction in enumerate(directions):

        if index == actual:
            continue

        cosine = np.clip(
            np.dot(
                target_direction,
                direction
            ),
            -1.0,
            1.0
        )

        angle = np.degrees(
            np.arccos(cosine)
        )

        angles.append(angle)

    return min(angles)


# ==========================================
# SELECT THE SAME SIX ERRORS AS THE XY PLOT
# ==========================================

errors = []

for index, (sequence, actual) in enumerate(dataset):

    predicted = int(
        predictions[index]
    )

    if predicted == actual:
        continue

    angle = smallest_target_angle(
        sequence,
        actual
    )

    aligned = (
        angle is not None
        and angle <= ANGLE_THRESHOLD
    )

    errors.append({
        "index": index,
        "actual": actual,
        "predicted": predicted,
        "aligned": aligned
    })

# Prioritize aligned errors, then retain trial order.
errors.sort(
    key=lambda error: (
        not error["aligned"],
        error["index"]
    )
)

selected_six = errors[:6]

if len(selected_six) < 6:
    raise RuntimeError(
        "Fewer than six prediction errors were found."
    )

selected = [
    selected_six[position]
    for position in SELECTED_POSITIONS
]


# ==========================================
# LOAD FULL RECORDED TRAJECTORY
# ==========================================

def load_full_trajectory(file_path):

    with file_path.open(
        newline="",
        encoding="utf-8"
    ) as file:

        rows = list(
            csv.DictReader(file)
        )

    if len(rows) < 2:
        raise ValueError(
            f"Not enough rows in {file_path.name}"
        )

    times = np.array([
        float(row["time_s"])
        for row in rows
    ])

    # Match IntentDataset:
    # time begins at the first recorded sample.
    times = times - times[0]

    if not np.isfinite(times).all():
        raise ValueError(
            f"Invalid timestamps: {file_path.name}"
        )

    if not np.all(np.diff(times) > 0):
        raise ValueError(
            f"Timestamps are not increasing: "
            f"{file_path.name}"
        )

    xyz = np.array([
        [
            float(row["ee_x"]),
            float(row["ee_y"]),
            float(row["ee_z"])
        ]
        for row in rows
    ])

    if not np.isfinite(xyz).all():
        raise ValueError(
            f"Invalid XYZ value: {file_path.name}"
        )

    # Record the original starting height.
    starting_z = xyz[0, 2]

    # Express the trajectory relative to its start.
    xyz = xyz - xyz[0]

    return times, xyz, starting_z


# ==========================================
# SET EQUAL XYZ SCALING
# ==========================================

def set_cube_limits(ax, points):

    minimum = points.min(axis=0)
    maximum = points.max(axis=0)

    center = (minimum + maximum) / 2.0

    # Use the largest spatial range for every axis.
    # One metre will have the same scale in X, Y and Z.
    largest_range = np.max(
        maximum - minimum
    )

    half_range = max(
        largest_range * 0.58,
        0.05
    )

    ax.set_xlim(
        center[0] - half_range,
        center[0] + half_range
    )

    ax.set_ylim(
        center[1] - half_range,
        center[1] + half_range
    )

    ax.set_zlim(
        center[2] - half_range,
        center[2] + half_range
    )

    ax.set_box_aspect((1, 1, 1))


# ==========================================
# CREATE TWO 3D PLOTS
# ==========================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 13,
    "savefig.dpi": 300
})

fig = plt.figure(
    figsize=(14, 7),
    constrained_layout=True
)

for plot_number, error in enumerate(selected, start=1):

    ax = fig.add_subplot(
        1,
        2,
        plot_number,
        projection="3d"
    )

    index = error["index"]
    file_path = files[index]

    sequence, actual = dataset[index]

    # Exact partial trajectory used by the model.
    partial = sequence[:, 0:3].numpy()

    # Ball XY positions relative to the initial EE position.
    balls_xy = (
        sequence[0, 6:12]
        .numpy()
        .reshape(3, 2)
    )

    times, full, starting_z = load_full_trajectory(
        file_path
    )

    # At 20 Hz, 100 samples correspond to:
    # 0.00, 0.05, ..., 4.95 seconds.
    cutoff_time = (
        round(SECONDS * SAMPLE_RATE) - 1
    ) / SAMPLE_RATE

    if times[-1] < cutoff_time:
        raise ValueError(
            f"Trial is shorter than cutoff: "
            f"{file_path.name}"
        )

    # Interpolate the original recording at the cutoff.
    cutoff_point = np.array([
        np.interp(
            cutoff_time,
            times,
            full[:, axis]
        )
        for axis in range(3)
    ])

    # Start remaining trajectory at the cutoff.
    remaining = np.vstack([
        cutoff_point,
        full[times > cutoff_time]
    ])

    # ======================================
    # PLOT RECORDED TRAJECTORY
    # ======================================

    # Gray dashed line: human-recorded continuation.
    ax.plot(
        remaining[:, 0],
        remaining[:, 1],
        remaining[:, 2],
        color="#888888",
        linestyle="--",
        linewidth=2
    )

    # Blue line: observed motion used for prediction.
    ax.plot(
        partial[:, 0],
        partial[:, 1],
        partial[:, 2],
        color="#0072B2",
        linewidth=3
    )

    # Start of movement.
    ax.scatter(
        partial[0, 0],
        partial[0, 1],
        partial[0, 2],
        color="black",
        marker="o",
        s=45
    )

    # Position at the prediction cutoff.
    ax.scatter(
        partial[-1, 0],
        partial[-1, 1],
        partial[-1, 2],
        color="black",
        marker="x",
        s=75,
        linewidths=2
    )

    # ======================================
    # PLOT BALLS AT TABLE-SURFACE HEIGHT
    # ======================================

    # The graph uses coordinates relative to the
    # starting end-effector position.
    #
    # Therefore:
    # relative table height =
    # table height in link_base - starting EE height.
    table_z_relative = (
        TABLE_Z_IN_BASE - starting_z
    )

    ball_z = np.full(
        len(balls_xy),
        table_z_relative
    )

    for ball_index, label in enumerate(LABELS):

        ax.scatter(
            balls_xy[ball_index, 0],
            balls_xy[ball_index, 1],
            ball_z[ball_index],
            color=COLORS[label],
            marker="*",
            s=170,
            edgecolor="black",
            linewidth=0.7
        )

    # Include balls when calculating axis limits.
    balls_xyz = np.column_stack([
        balls_xy,
        ball_z
    ])

    all_points = np.vstack([
        partial,
        remaining,
        balls_xyz
    ])

    set_cube_limits(
        ax,
        all_points
    )

    # ======================================
    # LABELS AND VIEW
    # ======================================

    actual_name = LABELS[actual]

    predicted_name = LABELS[
        error["predicted"]
    ]

    ax.set_title(
        f"Actual: {actual_name}  |  "
        f"Predicted: {predicted_name}",
        pad=15
    )

    ax.set_xlabel(
        "Relative X (m)",
        labelpad=16
    )

    ax.set_ylabel(
        "Relative Y (m)",
        labelpad=16
    )

    ax.set_zlabel(
        "Relative Z (m)",
        labelpad=16
    )

    ax.tick_params(
        axis="both",
        labelsize=9,
        pad=3
    )

    ax.view_init(
        elev=22,
        azim=-60
    )

    print(
        f"Plot {plot_number}: {file_path.name} | "
        f"Actual: {actual_name} | "
        f"Predicted: {predicted_name}"
    )


# ==========================================
# SHARED LEGEND
# ==========================================

legend_items = [
    Line2D(
        [0], [0],
        color="#0072B2",
        linewidth=3,
        label="Observed trajectory"
    ),

    Line2D(
        [0], [0],
        color="#888888",
        linestyle="--",
        linewidth=2,
        label="Remaining recorded trajectory"
    ),

    Line2D(
        [0], [0],
        color="black",
        marker="o",
        linestyle="None",
        markersize=6,
        label="Start"
    ),

    Line2D(
        [0], [0],
        color="black",
        marker="x",
        linestyle="None",
        markersize=8,
        markeredgewidth=2,
        label="Prediction cutoff"
    ),

    Line2D(
        [0], [0],
        color="#555555",
        marker="*",
        linestyle="None",
        markersize=11,
        label="Ball XY at table height"
    )
]

fig.legend(
    handles=legend_items,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.045),
    ncol=3,
    fontsize=10
)

fig.text(
    0.5,
    0.01,
    "Stars show ball XY positions projected onto "
    "the assumed table surface.",
    ha="center",
    fontsize=9
)

fig.suptitle(
    f"Recorded 3D Trajectories: "
    f"Random Forest Errors at {SECONDS:.1f} s",
    fontsize=16,
    fontweight="bold"
)


# ==========================================
# SAVE
# ==========================================

png_path = (
    OUTPUT_DIR / "rf_errors_partial_full_3d.png"
)

svg_path = (
    OUTPUT_DIR / "rf_errors_partial_full_3d.svg"
)

fig.savefig(
    png_path,
    bbox_inches="tight"
)

fig.savefig(
    svg_path,
    bbox_inches="tight"
)

print(f"\nSaved: {png_path}")
print(f"Saved: {svg_path}")
print("Final held-out test trials were NOT used.")

plt.show()