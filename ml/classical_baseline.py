
import numpy as np

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss

from dataset import IntentDataset, DATA_DIR, LABELS


# =====================================
# EXTRACT FEATURES FOR CLASSICAL ML
# =====================================

def extract_features(dataset, mode):
    X, y = [], []

    for sequence, label in dataset:
        data = sequence.numpy()
        n = len(data)

        # End-effector motion
        ee = data[:, 0:3]
        velocity = data[:, 3:6]

        # Ball positions relative to initial EE
        balls = data[0, 6:12].reshape(3, 2)

        movement = ee[-1, :2]

        # Direction similarity to each ball
        movement_norm = max(np.linalg.norm(movement), 1e-8)
        ball_norms = np.maximum(
            np.linalg.norm(balls, axis=1),
            1e-8
        )

        direction_scores = (
            balls @ movement
        ) / (ball_norms * movement_norm)

        # Distance to each ball at cutoff
        distances = np.linalg.norm(
            balls - movement[None, :],
            axis=1
        )

        # Basic motion features
        features = [
            ee[n // 2],                # Midpoint XYZ
            ee[-1],                    # Final displacement XYZ
            velocity[:n // 2].mean(0),
            velocity[n // 2:].mean(0),
            balls.flatten(),           # 6 ball coordinates
            direction_scores,          # 3 direction scores
            distances                 # 3 distances
        ]

        if mode == "full":
            joints = data[:, 12:19]

            features.extend([
                joints[0],                 # Initial angles
                joints[n // 2] - joints[0],
                joints[-1] - joints[0]
            ])

        X.append(np.concatenate(features))
        y.append(label)

    return np.asarray(X), np.asarray(y)


# =====================================
# TRAIN AND VALIDATE
# =====================================

def main():

    results = []

    print("\nCLASSICAL ML BASELINES")
    print("=" * 75)

    for mode in ("basic", "full"):
        for seconds in (2.0, 2.5, 3.0):

            train_data = IntentDataset(
                DATA_DIR / "train",
                seconds=seconds,
                mode=mode
            )

            val_data = IntentDataset(
                DATA_DIR / "val",
                seconds=seconds,
                mode=mode
            )

            X_train, y_train = extract_features(
                train_data, mode
            )

            X_val, y_val = extract_features(
                val_data, mode
            )

            models = {
                "Logistic Regression": make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        C=0.5,
                        max_iter=2000,
                        random_state=42
                    )
                ),

                "Random Forest": RandomForestClassifier(
                    n_estimators=200,
                    max_depth=4,
                    min_samples_leaf=3,
                    random_state=42,
                    n_jobs=-1
                )
            }

            for name, model in models.items():

                model.fit(X_train, y_train)

                train_pred = model.predict(X_train)
                val_pred = model.predict(X_val)

                train_acc = accuracy_score(
                    y_train, train_pred
                )

                val_acc = accuracy_score(
                    y_val, val_pred
                )

                val_loss = log_loss(
                    y_val,
                    model.predict_proba(X_val),
                    labels=np.arange(len(LABELS))
                )

                results.append((
                    name, mode, seconds,
                    train_acc, val_acc, val_loss
                ))

                print(
                    f"{name:20} | "
                    f"{mode:5} | "
                    f"{seconds:.1f}s | "
                    f"Train: {train_acc:6.1%} | "
                    f"Val: {val_acc:6.1%} | "
                    f"Loss: {val_loss:.4f}"
                )

    print("\n" + "=" * 75)
    print("BEST VALIDATION RESULT")

    best = min(results, key=lambda r: r[5])

    print(f"Model: {best[0]}")
    print(f"Features: {best[1]}")
    print(f"Observation: {best[2]:.1f}s")
    print(f"Train accuracy: {best[3]:.1%}")
    print(f"Validation accuracy: {best[4]:.1%}")
    print(f"Validation loss: {best[5]:.4f}")

    print("\nTest dataset was NOT used.")


if __name__ == "__main__":
    main()
