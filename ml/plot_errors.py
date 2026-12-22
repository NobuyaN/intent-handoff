
from pathlib import Path
import matplotlib.pyplot as plt

from dataset import IntentDataset, DATA_DIR, LABELS
from compare_baseline import geometric_predictions

SECONDS = 3.0
OUT = Path("plots/geometry_errors")
OUT.mkdir(parents=True, exist_ok=True)

errors = []

for split in ("train", "val"):
    dataset = IntentDataset(
        DATA_DIR / split,
        seconds=SECONDS,
        mode="basic"
    )

    for i, (x, actual) in enumerate(dataset):
        pred = geometric_predictions(x)["direction"]

        if pred != actual:
            errors.append((split, i, x.numpy(), actual, pred))

print(f"Incorrect predictions: {len(errors)}")

# Plot 12 errors per page
for start in range(0, len(errors), 12):
    page = start // 12 + 1

    fig, axes = plt.subplots(3, 4, figsize=(16, 11))

    for ax in axes.flat:
        ax.set_visible(False)

    for ax, (split, i, x, actual, pred) in zip(
        axes.flat, errors[start:start + 12]
    ):
        ax.set_visible(True)

        # End-effector XY trajectory relative to start
        xy = x[:, :2]

        # Ball positions relative to initial EE
        balls = x[0, 6:12].reshape(3, 2)

        ax.plot(xy[:, 0], xy[:, 1], "k-", linewidth=2)
        ax.plot(0, 0, "ko", markersize=6)
        ax.plot(xy[-1, 0], xy[-1, 1], "kx", markersize=9)

        for j, color in enumerate(LABELS):
            ax.scatter(
                balls[j, 0],
                balls[j, 1],
                c=color,
                s=110,
                marker="*",
                edgecolors="black",
                linewidths=0.5
            )

        predicted = LABELS[pred] if pred is not None else "none"

        ax.set_title(
            f"{split} #{i}\n"
            f"Actual: {LABELS[actual]} | Pred: {predicted}",
            fontsize=10
        )

        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.3)
        ax.set_xlabel("Relative X (m)")
        ax.set_ylabel("Relative Y (m)")

    fig.suptitle(
        f"Geometric Prediction Errors — {SECONDS}s\n"
        "Black line: EE trajectory | Stars: ball positions",
        fontsize=15
    )

    fig.tight_layout()
    path = OUT / f"errors_page_{page:02d}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)

    print(f"Saved: {path}")

print("Done.")
