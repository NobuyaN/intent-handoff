import csv
from pathlib import Path

import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix
from dataset import IntentDataset, DATA_DIR, LABELS
from classical_baseline import extract_features


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "checkpoints_final"
    / "random_forest_basic_5.0s.joblib"
)

PLOT_DIR = ROOT / "plots"
PLOT_DIR.mkdir(exist_ok=True)

SECONDS = 5.0
MODE = "basic"

COLORS = {
    "red": "#E53935",
    "green": "#2EAD46",
    "blue": "#1565C0"
}


# Load existing trained model
checkpoint = joblib.load(MODEL_PATH)
model = checkpoint["model"]


# Load final test dataset
dataset = IntentDataset(
    DATA_DIR / "test",
    seconds=SECONDS,
    mode=MODE
)

files = sorted(
    (DATA_DIR / "test").glob("trial_*_fk.csv")
)

X, y = extract_features(dataset, MODE)
y = np.asarray(y)

predictions = model.predict(X)

assert len(files) == len(y)
assert np.array_equal(
    y, np.array([label for _, label in dataset])
)


# Confirm original test result
correct = np.sum(predictions == y)

print(f"Test accuracy: {correct}/{len(y)}")
print(confusion_matrix(
    y, predictions, labels=[0, 1, 2]
))

error_indices = np.where(predictions != y)[0]

print(f"\nIncorrect predictions: {len(error_indices)}")

if len(y) != 25 or correct != 23:
    raise RuntimeError(
        "Results do not match the original final evaluation."
    )


# Read trajectory
def load_trajectory(path):

    with path.open() as f:
        rows = list(csv.DictReader(f))

    t = np.array([
        float(r["time_s"]) for r in rows
    ])

    t -= t[0]

    ee = np.array([
        [float(r["ee_x"]), float(r["ee_y"])]
        for r in rows
    ])

    balls = np.array([
        [
            float(rows[0][f"{color}_x"]),
            float(rows[0][f"{color}_y"])
        ]
        for color in LABELS
    ])

    origin = ee[0].copy()

    return t, ee - origin, balls - origin


# Prepare error trajectories
errors = []

for i in error_indices:

    t, ee, balls = load_trajectory(files[i])

    actual = LABELS[int(y[i])]
    predicted = LABELS[int(predictions[i])]

    sequence, label = dataset[i]

    # Actual resampled XY displacement used by the model
    observed = sequence[:, :2].numpy()

    remaining = np.vstack([
        observed[-1],
        ee[t > SECONDS]
    ])

    errors.append({
        "observed": observed,
        "remaining": remaining,
        "balls": balls,
        "actual": actual,
        "predicted": predicted
    })

    print(f"\n{files[i].name}")
    print(f"Actual: {actual}")
    print(f"Predicted: {predicted}")


# Calculate shared plot limits
all_points = np.vstack([
    points
    for error in errors
    for points in (
        error["observed"],
        error["remaining"],
        error["balls"]
    )
])

minimum = all_points.min(axis=0)
maximum = all_points.max(axis=0)

center = (minimum + maximum) / 2
span = max(maximum - minimum) + 0.10


# Create figure
plt.rcParams.update({
    "font.size": 13,
    "axes.titlesize": 15,
    "axes.labelsize": 14
})

fig, axes = plt.subplots(
    1, len(errors),
    figsize=(11, 5.8),
    squeeze=False
)

for ax, error in zip(axes[0], errors):

    observed = error["observed"]
    remaining = error["remaining"]
    balls = error["balls"]

    # Remaining recorded human trajectory
    ax.plot(
        remaining[:, 0],
        remaining[:, 1],
        "--",
        color="gray",
        linewidth=2,
        label="Remaining trajectory"
    )

    # Observed trajectory
    ax.plot(
        observed[:, 0],
        observed[:, 1],
        color="black",
        linewidth=2.8,
        label="Observed trajectory"
    )

    # Starting position
    ax.scatter(
        0, 0,
        color="black",
        s=65,
        zorder=5,
        label="Start"
    )

    # Prediction cutoff
    ax.scatter(
        *observed[-1],
        marker="x",
        color="black",
        s=100,
        linewidth=2.5,
        zorder=6,
        label="Prediction cutoff"
    )

    # Ball positions
    for color, point in zip(LABELS, balls):

        ax.scatter(
            *point,
            marker="*",
            s=260,
            color=COLORS[color],
            edgecolor="black",
            linewidth=0.7,
            zorder=7
        )

    ax.set_title(
        f"Actual: {error['actual'].capitalize()} | "
        f"Predicted: {error['predicted'].capitalize()}"
    )

    ax.set_xlabel("Relative X (m)")
    ax.set_ylabel("Relative Y (m)")

    ax.set_xlim(
        center[0] - span / 2,
        center[0] + span / 2
    )

    ax.set_ylim(
        center[1] - span / 2,
        center[1] + span / 2
    )

    ax.set_aspect("equal")
    ax.grid(alpha=0.2)


fig.suptitle(
    "Final Test Prediction Errors at 5 Seconds",
    fontsize=19,
    fontweight="bold"
)

handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=4,
    frameon=False,
    fontsize=11
)

fig.tight_layout(rect=[0, 0.08, 1, 0.92])

output = PLOT_DIR / "final_test_error_trajectories.png"

fig.savefig(
    output,
    dpi=300,
    bbox_inches="tight"
)

print(f"\nSaved: {output}")

plt.show()