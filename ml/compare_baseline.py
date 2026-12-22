
from pathlib import Path

import torch
import torch.nn.functional as F

from dataset import IntentDataset, DATA_DIR, LABELS
from model import IntentLSTM


CHECKPOINT_DIR = Path("checkpoints")


# ==========================================
# GEOMETRIC BASELINES
# ==========================================

def geometric_predictions(sequence):
    """
    Sequence features (Model A):
    0:3   = EE displacement XYZ
    3:6   = EE velocity XYZ
    6:12  = Relative ball XY positions

    Return predictions from three simple methods.
    """

    # Ball directions from initial EE position
    balls_start = sequence[0, 6:12].reshape(3, 2)

    # Ball directions from EE at observation cutoff
    balls_end = sequence[-1, 6:12].reshape(3, 2)

    # Total EE XY movement during observation
    movement = sequence[-1, :2]

    # Baseline 1: Nearest ball at the START
    initial_nearest = torch.linalg.norm(
        balls_start, dim=1
    ).argmin().item()

    # Baseline 2: Nearest ball at the CUTOFF
    final_nearest = torch.linalg.norm(
        balls_end, dim=1
    ).argmin().item()

    # Baseline 3: Movement direction
    movement_length = torch.linalg.norm(movement)

    if movement_length < 0.005:
        # Less than 5 mm XY movement:
        # Cannot reliably determine direction
        direction_prediction = None
    else:
        movement_unit = movement / movement_length

        ball_units = balls_start / (
            torch.linalg.norm(
                balls_start, dim=1, keepdim=True
            ).clamp_min(1e-8)
        )

        # Cosine similarity to each ball direction
        scores = ball_units @ movement_unit

        direction_prediction = scores.argmax().item()

    return {
        "initial_nearest": initial_nearest,
        "cutoff_nearest": final_nearest,
        "direction": direction_prediction,
    }


# ==========================================
# EVALUATE SAVED LSTM CHECKPOINT
# ==========================================

def evaluate_lstm(dataset, mode, seconds):

    checkpoint_path = CHECKPOINT_DIR / (
        f"lstm_{mode}_{seconds:.1f}s.pt"
    )

    if not checkpoint_path.exists():
        print(f"Missing checkpoint: {checkpoint_path}")
        return None

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    if tuple(checkpoint["labels"]) != LABELS:
        raise ValueError("Checkpoint labels do not match")

    model = IntentLSTM(
        input_size=checkpoint["input_size"],
        hidden_size=checkpoint["hidden_size"]
    )

    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    mean = checkpoint["mean"]
    std = checkpoint["std"]

    x = torch.stack([sample for sample, _ in dataset])
    y = torch.tensor([label for _, label in dataset])

    with torch.no_grad():
        normalized = (x - mean) / std

        logits = model(normalized)

        predictions = logits.argmax(dim=1)

        accuracy = (
            (predictions == y).float().mean().item()
        )

        loss = F.cross_entropy(logits, y).item()

    return accuracy, loss


# ==========================================
# COMPARE ALL METHODS
# ==========================================

def main():

    print("\nVALIDATION RESULTS")
    print("=" * 65)

    for seconds in (2.0, 2.5, 3.0):

        basic_data = IntentDataset(
            DATA_DIR / "val",
            seconds=seconds,
            mode="basic"
        )

        actual = []
        methods = {
            "initial_nearest": [],
            "cutoff_nearest": [],
            "direction": []
        }

        for sequence, label in basic_data:
            actual.append(label)

            predictions = geometric_predictions(sequence)

            for name, prediction in predictions.items():
                methods[name].append(prediction)

        n = len(actual)

        print(f"\nObservation: {seconds:.1f}s")
        print("-" * 65)

        for name, predictions in methods.items():

            correct = sum(
                p == y
                for p, y in zip(predictions, actual)
                if p is not None
            )

            abstained = sum(p is None for p in predictions)

            # Abstentions count as incorrect
            accuracy = correct / n

            print(
                f"{name:20s}: "
                f"{correct:2d}/{n} = {accuracy:6.1%}"
                f"  (abstained: {abstained})"
            )

        for mode in ("basic", "full"):

            dataset = IntentDataset(
                DATA_DIR / "val",
                seconds=seconds,
                mode=mode
            )

            result = evaluate_lstm(
                dataset, mode, seconds
            )

            if result is not None:
                accuracy, loss = result

                print(
                    f"LSTM {mode:15s}: "
                    f"{accuracy:6.1%} "
                    f"(loss={loss:.4f})"
                )

    print("\nRandom guessing baseline: 33.3%")
    print("Evaluation used VALIDATION trials only.")
    print("TEST trials remain untouched.")


if __name__ == "__main__":
    main()
