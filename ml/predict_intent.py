import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

from classical_baseline import extract_features
from dataset import LABELS


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "checkpoints_final"
    / "random_forest_basic_5.0s.joblib"
)


def main():

    payload = json.load(sys.stdin)

    t = np.asarray(payload["timestamps"])
    ee = np.asarray(payload["positions"])
    balls = np.asarray(payload["balls"]).reshape(3, 2)

    # Only use measurements within the observation window
    t -= t[0]

    mask = t <= 5.0
    t = t[mask]
    ee = ee[mask]

    if len(t) < 80 or t[-1] < 4.85:
        raise RuntimeError("Insufficient trajectory data")

    if np.max(np.diff(t)) > 0.2:
        raise RuntimeError("Trajectory contains large sampling gaps")

    # Same 20 Hz resampling as training
    sample_times = np.arange(100) / 20.0

    ee = np.column_stack([
        np.interp(sample_times, t, ee[:, i])
        for i in range(3)
    ])

    displacement = ee - ee[0]

    velocity = np.gradient(
        ee, 0.05, axis=0
    )

    relative_balls = (
        balls[None, :, :] - ee[:, None, :2]
    ).reshape(100, 6)

    features = np.concatenate([
        displacement,
        velocity,
        relative_balls
    ], axis=1)

    sequence = torch.tensor(
        features,
        dtype=torch.float32
    )

    # Reuse the original classical ML feature extraction
    X, _ = extract_features(
        [(sequence, 0)],
        "basic"
    )

    checkpoint = joblib.load(MODEL_PATH)
    model = checkpoint["model"]

    assert X.shape[1] == checkpoint["n_features"]

    prediction = int(model.predict(X)[0])
    probabilities = model.predict_proba(X)[0]

    print("\nINTENT PREDICTION")
    print("=" * 40)

    for label_id, probability in zip(
        model.classes_, probabilities
    ):
        print(
            f"{LABELS[int(label_id)]:6s}: "
            f"{probability:.1%}"
        )

    print(f"\nPredicted target: {LABELS[prediction]}")
    print(f"Model confidence score: {max(probabilities):.1%}")
    print("=" * 40)


if __name__ == "__main__":
    main()