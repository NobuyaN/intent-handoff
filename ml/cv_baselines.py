
import numpy as np

from torch.utils.data import ConcatDataset

from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss

from dataset import IntentDataset, DATA_DIR, LABELS
from classical_baseline import extract_features
from compare_baseline import geometric_predictions


SECONDS = (2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
MODES = ("basic", "full")
SEED = 42


def load_data(seconds, mode):
    train = IntentDataset(
        DATA_DIR / "train",
        seconds=seconds,
        mode=mode
    )

    val = IntentDataset(
        DATA_DIR / "val",
        seconds=seconds,
        mode=mode
    )

    # Combine 99 + 13 development trials
    return ConcatDataset([train, val])


def make_models():
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.5,
                max_iter=2000,
                random_state=SEED
            )
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=4,
            min_samples_leaf=3,
            random_state=SEED,
            n_jobs=-1
        )
    }


def main():
    results = []

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED
    )

    reference_labels = None

    for seconds in SECONDS:
        for mode in MODES:

            dataset = load_data(seconds, mode)
            X, y = extract_features(dataset, mode)

            # Same trials and ordering for every configuration
            if reference_labels is None:
                reference_labels = y.copy()
            else:
                assert np.array_equal(y, reference_labels)

            folds = list(cv.split(X, y))

            for name, model in make_models().items():
                accuracies = []
                losses = []

                for train_idx, val_idx in folds:

                    # Train only on this fold's training trials
                    model.fit(X[train_idx], y[train_idx])

                    predictions = model.predict(X[val_idx])
                    probabilities = model.predict_proba(
                        X[val_idx]
                    )

                    accuracy = accuracy_score(
                        y[val_idx], predictions
                    )

                    loss = log_loss(
                        y[val_idx],
                        probabilities,
                        labels=np.arange(len(LABELS))
                    )

                    accuracies.append(accuracy)
                    losses.append(loss)

                mean_acc = np.mean(accuracies)
                std_acc = np.std(accuracies)
                mean_loss = np.mean(losses)

                results.append((
                    name, mode, seconds,
                    mean_acc, std_acc, mean_loss
                ))

                print(
                    f"{name:20} | "
                    f"{mode:5} | {seconds:.1f}s | "
                    f"Accuracy: {mean_acc:.1%} "
                    f"+/- {std_acc:.1%} | "
                    f"Loss: {mean_loss:.4f}"
                )

        # Geometric direction baseline
        basic_data = load_data(seconds, "basic")
        y = np.array([label for _, label in basic_data])

        predictions = [
            geometric_predictions(sequence)["direction"]
            for sequence, _ in basic_data
        ]

        fold_scores = []

        for _, val_idx in cv.split(np.zeros(len(y)), y):
            correct = sum(
                predictions[i] == y[i]
                for i in val_idx
            )
            fold_scores.append(correct / len(val_idx))

        print(
            f"{'Geometric Direction':20} | "
            f"{'basic':5} | {seconds:.1f}s | "
            f"Accuracy: {np.mean(fold_scores):.1%} "
            f"+/- {np.std(fold_scores):.1%}"
        )

        print("-" * 75)

    # Rank by cross-validation loss
    results.sort(key=lambda r: r[5])

    print("\nBEST CLASSICAL MODEL (BY CV LOSS)")
    best = results[0]

    print(f"Model: {best[0]}")
    print(f"Features: {best[1]}")
    print(f"Observation: {best[2]:.1f}s")
    print(f"Mean accuracy: {best[3]:.1%}")
    print(f"Accuracy std: {best[4]:.1%}")
    print(f"Mean loss: {best[5]:.4f}")

    print("\nUsed: 225 train + validation trials")
    print("Test trials: NOT USED")


if __name__ == "__main__":
    main()
