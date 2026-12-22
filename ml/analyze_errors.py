
from collections import Counter
from torch.utils.data import ConcatDataset
import torch

from dataset import IntentDataset, DATA_DIR, LABELS
from compare_baseline import geometric_predictions


for seconds in (2.0, 2.5, 3.0):
    data = ConcatDataset([
        IntentDataset(DATA_DIR / "train", seconds, "basic"),
        IntentDataset(DATA_DIR / "val", seconds, "basic"),
    ])

    confusion = torch.zeros(3, 3, dtype=torch.int32)
    correct = 0
    total = len(data)
    motion_correct = []
    motion_wrong = []

    for sequence, actual in data:
        pred = geometric_predictions(sequence)["direction"]
        displacement = torch.linalg.norm(
            sequence[-1, :2]
        ).item()

        if pred is not None:
            confusion[actual, pred] += 1

        if pred == actual:
            correct += 1
            motion_correct.append(displacement)
        else:
            motion_wrong.append(displacement)

    def avg(values):
        return sum(values) / len(values) if values else 0

    print(f"\nObservation: {seconds:.1f}s")
    print(f"Accuracy: {correct}/{total} = {correct / total:.1%}")
    print("Confusion matrix:")
    print("Rows = actual, columns = predicted")
    print("Order: red, green, blue")
    print(confusion.numpy())

    print(
        f"Avg XY movement (correct): "
        f"{avg(motion_correct)*100:.1f} cm"
    )
    print(
        f"Avg XY movement (wrong): "
        f"{avg(motion_wrong)*100:.1f} cm"
    )
