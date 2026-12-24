import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ==========================================
# SETUP
# ==========================================

OUTPUT = Path(__file__).resolve().parents[1] / "plots"
OUTPUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "axes.titlesize": 17,
    "axes.labelsize": 14,
    "legend.fontsize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 300
})

seconds = np.array([2.0, 2.5, 3.0, 4.0, 5.0, 6.0])

colors = {
    "cosine": "#666666",
    "lr": "#E69F00",
    "rf": "#0072B2",
    "lstm": "#009E73"
}


# ==========================================
# EXPERIMENTAL RESULTS
# ==========================================

cosine = [72.4, 74.7, 76.4, 79.1, 83.6, 86.7]

lr_a = [70.7, 72.9, 74.7, 79.6, 81.3, 82.2]
lr_b = [70.2, 70.7, 72.0, 78.7, 80.4, 82.2]

rf_a = [75.6, 77.3, 78.7, 84.0, 86.2, 89.8]
rf_b = [72.0, 76.4, 78.7, 84.0, 85.8, 88.4]

lstm_a = [59.1, 59.1, 60.9, 66.7, 72.0, 76.0]
lstm_b = [40.9, 49.3, 55.1, 49.8, 54.7, 54.7]

# Z-axis ablation: Random Forest

rf_xy_all = [72.0, 75.1, 75.1, 80.9, 82.7, 86.2]
rf_xyz_all = rf_a

rf_xy_aligned = [50.0, 54.5, 56.8, 59.1, 54.5, 63.6]
rf_xyz_aligned = [56.8, 61.4, 63.6, 65.9, 68.2, 70.5]

# Remaining distance in cm

remaining_xy = np.array([
    31.6, 29.8, 28.1, 24.6, 21.3, 18.2
])

remaining_xyz = np.array([
    35.0, 33.2, 31.3, 27.5, 23.6, 19.7
])


def save_figure(fig, name):

    fig.tight_layout()

    fig.savefig(
        OUTPUT / f"{name}.png",
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT / f"{name}.svg",
        bbox_inches="tight"
    )


# ==========================================
# FIGURE 1: PREDICTION METHOD COMPARISON
# ==========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5.5),
    sharey=True
)

for ax, title, lr, rf, lstm in [
    (axes[0], "Model A", lr_a, rf_a, lstm_a),
    (axes[1], "Model B", lr_b, rf_b, lstm_b)
]:

    ax.plot(
        seconds, cosine,
        "o--",
        color=colors["cosine"],
        label="Cosine similarity"
    )

    ax.plot(
        seconds, lr,
        "s-",
        color=colors["lr"],
        label="Logistic Regression"
    )

    ax.plot(
        seconds, rf,
        "o-",
        color=colors["rf"],
        linewidth=2.5,
        label="Random Forest"
    )

    ax.plot(
        seconds, lstm,
        "^-",
        color=colors["lstm"],
        label="LSTM"
    )

    ax.axhline(
        100 / 3,
        color="lightgray",
        linestyle=":",
        label="Uniform random guess"
    )

    ax.set_title(title)
    ax.set_xlabel("Observation time (s)")
    ax.set_xticks(seconds)
    ax.set_ylim(25, 100)
    ax.grid(alpha=0.25)

axes[0].set_ylabel("Accuracy (%)")

axes[1].legend(loc="lower right")

fig.suptitle(
    "Prediction Accuracy Across Observation Windows",
    fontsize=19
)

save_figure(fig, "01_prediction_accuracy")


# ==========================================
# FIGURE 2: MODEL A VS MODEL B AT 5 SECONDS
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5.5))

methods = [
    "Logistic\nRegression",
    "Random\nForest",
    "LSTM"
]

model_a = [81.3, 86.2, 72.0]
model_b = [80.4, 85.8, 54.7]

# Standard deviations across five folds
std_a = [7.6, 5.1, 4.1]
std_b = [3.6, 6.7, 9.0]

x = np.arange(len(methods))
width = 0.32

bars_a = ax.bar(
    x - width / 2,
    model_a,
    width,
    yerr=std_a,
    capsize=4,
    color="#185F7B",
    label="Model A"
)

bars_b = ax.bar(
    x + width / 2,
    model_b,
    width,
    yerr=std_b,
    capsize=4,
    color="#9DBCC9",
    label="Model B"
)

ax.axhline(
    83.6,
    linestyle="--",
    color="#555555",
    label="Cosine similarity: 83.6%"
)

for bars in (bars_a, bars_b):
    for bar in bars:
        height = bar.get_height()

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height - 8,
            f"{height:.1f}%",
            ha="center",
            color="white" if bars is bars_a else "#103E55",
            fontweight="bold"
        )

ax.set_xticks(x)
ax.set_xticklabels(methods)
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 105)
ax.set_title("Effect of Input Feature Set at 5 Seconds")
ax.grid(axis="y", alpha=0.2)
ax.legend(loc="lower left")

save_figure(fig, "02_feature_comparison")


# ==========================================
# FIGURE 3: Z-AXIS ABLATION
# ==========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5.5),
    sharey=True
)

for ax, title, xy, xyz in [
    (
        axes[0],
        "All trials (n=225)",
        rf_xy_all,
        rf_xyz_all
    ),
    (
        axes[1],
        "Aligned trials (n=44)",
        rf_xy_aligned,
        rf_xyz_aligned
    )
]:

    ax.plot(
        seconds, xy,
        "s--",
        color="#999999",
        linewidth=2,
        label="XY"
    )

    ax.plot(
        seconds, xyz,
        "o-",
        color="#0072B2",
        linewidth=2.5,
        label="XYZ"
    )

    ax.set_title(title)
    ax.set_xlabel("Observation time (s)")
    ax.set_xticks(seconds)
    ax.set_ylim(30, 100)
    ax.grid(alpha=0.25)
    ax.legend()

axes[0].set_ylabel("Random Forest accuracy (%)")

axes[1].annotate(
    "+13.7 percentage points",
    xy=(5, 68.2),
    xytext=(3.6, 81),
    arrowprops=dict(arrowstyle="->")
)

fig.suptitle(
    "Effect of Vertical Motion on Intent Prediction",
    fontsize=19
)

save_figure(fig, "03_z_axis_ablation")


# ==========================================
# FIGURE 4: ACCURACY–DISTANCE TRADE-OFF
# ==========================================

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(
    remaining_xyz,
    rf_a,
    "o-",
    color="#0072B2",
    linewidth=2.5,
    markersize=8
)

for distance, accuracy, time in zip(
    remaining_xyz, rf_a, seconds
):

    ax.annotate(
        f"{time:.1f}s",
        (distance, accuracy),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center"
    )

# Highlight recommended handoff time
ax.scatter(
    remaining_xyz[4],
    rf_a[4],
    s=200,
    facecolors="none",
    edgecolors="#D55E00",
    linewidths=2.5,
    label="Proposed handoff: 5.0 s",
    zorder=5
)

ax.set_xlabel("Mean remaining 3D distance (cm)")
ax.set_ylabel("Random Forest accuracy (%)")

ax.set_title(
    "Prediction Accuracy vs. Remaining Reach Distance"
)

ax.set_xlim(17, 38)
ax.set_ylim(70, 95)

ax.grid(alpha=0.25)
ax.legend(loc="lower left")

save_figure(fig, "04_handoff_tradeoff")


print(f"Figures saved in: {OUTPUT}")

plt.show()