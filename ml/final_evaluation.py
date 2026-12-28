from pathlib import Path

import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    log_loss
)

from dataset import IntentDataset, DATA_DIR, LABELS
from classical_baseline import extract_features
from cv_baselines import load_data, make_models


SECONDS = 5.0
MODE = "basic"

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "checkpoints_final"
PLOT_DIR = ROOT / "plots"


def main():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load all development trials (train + validation)
    development_data = load_data(SECONDS, MODE)

    X_dev, y_dev = extract_features(
        development_data,
        MODE
    )

    assert len(y_dev) == 225

    print("FINAL MODEL TRAINING")
    print("=" * 60)
    print(f"Model: Random Forest")
    print(f"Feature set: {MODE}")
    print(f"Observation window: {SECONDS} seconds")
    print(f"Development trials: {len(y_dev)}")

    # 2. Reuse the Random Forest configuration from CV
    model = make_models()["Random Forest"]

    model.fit(X_dev, y_dev)

    # 3. Save the trained model before accessing the test set
    model_path = MODEL_DIR / "random_forest_basic_5.0s.joblib"

    joblib.dump({
        "model": model,
        "seconds": SECONDS,
        "mode": MODE,
        "labels": LABELS,
        "n_features": X_dev.shape[1]
    }, model_path)

    print(f"\nModel saved: {model_path}")

    # 4. Load the untouched test dataset
    test_data = IntentDataset(
        DATA_DIR / "test",
        seconds=SECONDS,
        mode=MODE
    )

    X_test, y_test = extract_features(
        test_data,
        MODE
    )

    assert len(y_test) == 25

    # 5. Predict intended targets
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    label_ids = np.arange(len(LABELS))

    if isinstance(LABELS, dict):
        if all(isinstance(k, str) for k in LABELS):
            class_names = [
                name for name, index in sorted(
                    LABELS.items(), key=lambda item: item[1]
                )
            ]
        else:
            class_names = [LABELS[i] for i in label_ids]
    else:
        class_names = list(LABELS)

    # 6. Calculate evaluation metrics
    accuracy = accuracy_score(y_test, predictions)

    loss = log_loss(
        y_test,
        probabilities,
        labels=label_ids
    )

    correct = np.sum(y_test == predictions)

    print("\nFINAL TEST RESULTS")
    print("=" * 60)
    print(f"Test trials: {len(y_test)}")
    print(f"Correct predictions: {correct}/{len(y_test)}")
    print(f"Accuracy: {accuracy:.1%}")
    print(f"Log loss: {loss:.4f}")

    print("\nClassification report:")

    print(classification_report(
        y_test,
        predictions,
        labels=label_ids,
        target_names=class_names,
        digits=3,
        zero_division=0
    ))

    # 7. Create confusion matrix
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=label_ids
    )

    print("Confusion matrix:")
    print(matrix)

    fig, ax = plt.subplots(figsize=(7, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=class_names
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(
        "Random Forest — Final Test Results\n"
        f"5.0 s | Accuracy: {accuracy:.1%}",
        fontsize=16
    )

    ax.set_xlabel("Predicted target", fontsize=13)
    ax.set_ylabel("Actual target", fontsize=13)

    plt.tight_layout()

    plot_path = PLOT_DIR / "final_test_confusion_matrix.png"

    plt.savefig(
        plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nConfusion matrix saved: {plot_path}")


if __name__ == "__main__":
    main()