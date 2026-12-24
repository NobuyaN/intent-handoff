from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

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

N_EXAMPLES = 6

# Used to prioritize errors involving aligned targets
ANGLE_THRESHOLD = 15.0

OUTPUT_DIR = (
    Path(__file__).resolve().parents[1] / "plots"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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
    sorted((DATA_DIR / "train").glob("trial_*_fk.csv"))
    + sorted((DATA_DIR / "val").glob("trial_*_fk.csv"))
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

    # Create a fresh Random Forest for each fold.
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
    and either of the other targets, measured from
    the starting end-effector position.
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

    # The angle is undefined if a ball is at the origin.
    if np.any(lengths < 1e-8):
        return None

    directions = balls / lengths[:, None]

    target_direction = directions[actual]

    angles = []

    for index, direction in enumerate(directions):

        if index == actual:
            continue

        cosine = np.clip(
            np.dot(target_direction, direction),
            -1.0,
            1.0
        )

        angle = np.degrees(
            np.arccos(cosine)
        )

        angles.append(angle)

    return min(angles)


# ==========================================
# SELECT INCORRECT PREDICTIONS
# ==========================================

errors = []

for index, (sequence, actual) in enumerate(dataset):

    predicted = int(predictions[index])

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

if not errors:
    raise RuntimeError(
        "No incorrect predictions were found."
    )

# Show aligned errors first.
# Within each group, keep the original trial ordering.
errors.sort(
    key=lambda error: (
        not error["aligned"],
        error["index"]
    )
)

selected = errors[:N_EXAMPLES]


# ==========================================
# PLOT STYLE
# ==========================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "savefig.dpi": 300
})


# ==========================================
# CREATE SIX XY PLOTS
# ==========================================

fig, axes = plt.subplots(
    2,
    3,
    figsize=(15, 8),
    constrained_layout=True
)

for ax, error in zip(axes.flat, selected):

    index = error["index"]

    sequence, actual = dataset[index]

    predicted = error["predicted"]

    data = sequence.numpy()

    # End-effector displacement relative to the start.
    trajectory = data[:, 0:2]

    # Ball XY positions relative to the starting end effector.
    balls = data[0, 6:12].reshape(3, 2)

    # Observed end-effector trajectory.
    ax.plot(
        trajectory[:, 0],
        trajectory[:, 1],
        color="black",
        linewidth=2
    )

    # Start position.
    ax.scatter(
        trajectory[0, 0],
        trajectory[0, 1],
        color="black",
        marker="o",
        s=45,
        zorder=5
    )

    # Position at the end of the observation window.
    ax.scatter(
        trajectory[-1, 0],
        trajectory[-1, 1],
        color="black",
        marker="x",
        s=70,
        linewidths=2,
        zorder=5
    )

    # Ball positions. No text labels beside the stars.
    for ball_index, label in enumerate(LABELS):

        ax.scatter(
            balls[ball_index, 0],
            balls[ball_index, 1],
            color=COLORS[label],
            marker="*",
            s=180,
            edgecolor="black",
            linewidth=0.7,
            zorder=4
        )

    # Make each plot square while preserving equal X/Y scaling.
    points = np.vstack([
        trajectory,
        balls
    ])

    minimum = points.min(axis=0)
    maximum = points.max(axis=0)

    center = (minimum + maximum) / 2

    half_range = max(
        (maximum - minimum).max() / 2,
        0.01
    ) * 1.18

    ax.set_xlim(
        center[0] - half_range,
        center[0] + half_range
    )

    ax.set_ylim(
        center[1] - half_range,
        center[1] + half_range
    )

    ax.set_aspect(
        "equal",
        adjustable="box"
    )

    actual_name = LABELS[actual]
    predicted_name = LABELS[predicted]

    ax.set_title(
        f"Actual: {actual_name}  |  "
        f"Predicted: {predicted_name}"
    )

    ax.set_xlabel("Relative X (m)")
    ax.set_ylabel("Relative Y (m)")

    ax.grid(alpha=0.3)


# Hide unused panels if fewer than six errors exist.
for ax in list(axes.flat)[len(selected):]:
    ax.set_visible(False)


fig.suptitle(
    f"Random Forest Prediction Errors at {SECONDS:.1f} s\n"
    "Black line: observed motion | Stars: ball positions",
    fontsize=17,
    fontweight="bold"
)


# ==========================================
# SAVE THE GRAPH
# ==========================================

png_path = OUTPUT_DIR / "rf_prediction_errors_5s_xy.png"
svg_path = OUTPUT_DIR / "rf_prediction_errors_5s_xy.svg"

fig.savefig(
    png_path,
    bbox_inches="tight"
)

fig.savefig(
    svg_path,
    bbox_inches="tight"
)


# ==========================================
# PRINT SELECTED TRIALS
# ==========================================

print(
    f"\nTotal prediction errors: "
    f"{len(errors)}/{len(dataset)}"
)

print("Selected examples:")

for number, error in enumerate(selected, start=1):

    index = error["index"]

    print(
        f"{number}. {files[index].name} | "
        f"Actual: {LABELS[error['actual']]} | "
        f"Predicted: {LABELS[error['predicted']]} | "
        f"Aligned: {error['aligned']}"
    )

print(f"\nSaved: {png_path}")
print(f"Saved: {svg_path}")
print("Final held-out test trials were NOT used.")

plt.show()