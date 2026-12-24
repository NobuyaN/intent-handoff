import numpy as np

from sklearn.model_selection import StratifiedKFold

from cv_baselines import load_data, make_models
from classical_baseline import extract_features


SECONDS = (2.0, 2.5, 3.0, 4.0, 5.0, 6.0)

# Angular threshold for ambiguous target directions
ANGLE_THRESHOLD = 15.0


def is_aligned(sequence, actual):

    balls = sequence[0, 6:12].numpy().reshape(3, 2)

    norms = np.linalg.norm(balls, axis=1)

    if np.any(norms < 1e-8):
        return False

    # Convert ball direction vectors to unit vectors
    units = balls / norms[:, None]

    target = units[actual]

    for i, other in enumerate(units):

        if i == actual:
            continue

        cosine = np.clip(
            np.dot(target, other),
            -1.0,
            1.0
        )

        angle = np.degrees(np.arccos(cosine))

        if angle <= ANGLE_THRESHOLD:
            return True

    return False


def main():

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    for seconds in SECONDS:

        dataset = load_data(seconds, "basic")

        # Existing XYZ feature extraction
        X_xyz, y = extract_features(dataset, "basic")

        # Remove Z displacement and Z velocity features
        X_xy = np.delete(
            X_xyz,
            [2, 5, 8, 11],
            axis=1
        )

        aligned = np.array([
            is_aligned(sequence, label)
            for sequence, label in dataset
        ])

        print(f"\nObservation: {seconds:.1f}s")
        print(f"Aligned trials: {aligned.sum()}/{len(y)}")

        feature_sets = {
            "XY": X_xy,
            "XYZ": X_xyz
        }

        for mode, X in feature_sets.items():

            for name, model in make_models().items():

                predictions = np.full(len(y), -1)

                fold_accuracies = []

                for train_idx, val_idx in cv.split(X, y):

                    model.fit(
                        X[train_idx],
                        y[train_idx]
                    )

                    pred = model.predict(X[val_idx])

                    predictions[val_idx] = pred

                    fold_accuracies.append(
                        np.mean(pred == y[val_idx])
                    )

                correct = predictions == y

                aligned_acc = (
                    correct[aligned].mean()
                    if aligned.any()
                    else float("nan")
                )

                print(
                    f"{name:20} | "
                    f"{mode:3} | "
                    f"All: {np.mean(fold_accuracies):.1%} | "
                    f"Aligned: {aligned_acc:.1%}"
                )

    print("\nTest trials: NOT USED")


if __name__ == "__main__":
    main()