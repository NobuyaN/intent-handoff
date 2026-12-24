from collections import Counter

from torch.utils.data import ConcatDataset

from dataset import IntentDataset, DATA_DIR
from compare_baseline import geometric_predictions


WINDOWS = (2.0, 2.5, 3.0, 4.0, 5.0, 6.0)

for seconds in WINDOWS:

    dataset = ConcatDataset([
        IntentDataset(DATA_DIR / "train", seconds, "basic"),
        IntentDataset(DATA_DIR / "val", seconds, "basic")
    ])

    correct = Counter()
    abstained = Counter()

    for sequence, actual in dataset:

        predictions = geometric_predictions(sequence)

        for method, predicted in predictions.items():

            if predicted is None:
                abstained[method] += 1

            elif predicted == actual:
                correct[method] += 1

    total = len(dataset)

    print(f"\nObservation: {seconds:.1f}s")

    for method in (
        "initial_nearest",
        "cutoff_nearest",
        "direction"
    ):
        print(
            f"{method:20s}: "
            f"{correct[method]}/{total} "
            f"= {correct[method] / total:.1%} "
            f"(Abstained: {abstained[method]})"
        )