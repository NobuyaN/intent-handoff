import csv
import shutil
from pathlib import Path
from collections import Counter

from sklearn.model_selection import train_test_split


DATA_DIR = Path("data")
OLD_SPLIT = DATA_DIR / "splits"
NEW_SPLIT = DATA_DIR / "splits_v2"

TARGET_COUNTS = {
    "train": 200,
    "val": 25,
    "test": 25
}

files = {f.name: f for f in DATA_DIR.glob("*_fk.csv")}


def get_label(file):
    with file.open() as f:
        return next(csv.DictReader(f))["target_label"]


# Preserve the existing dataset assignments
splits = {"train": [], "val": [], "test": []}
assigned = set()

for split in splits:
    for file in (OLD_SPLIT / split).glob("*_fk.csv"):
        if file.name not in files:
            if split == "test":
                raise ValueError(f"Missing original test trial: {file.name}")
            continue

        if file.name in assigned:
            raise ValueError(f"Overlapping trial: {file.name}")

        splits[split].append(files[file.name])
        assigned.add(file.name)

# Find newly recorded trials
new_files = [
    file for name, file in sorted(files.items())
    if name not in assigned
]

# Allocate new test trials
remaining, new_test = train_test_split(
    new_files,
    test_size=TARGET_COUNTS["test"] - len(splits["test"]),
    stratify=[get_label(f) for f in new_files],
    random_state=42
)

# Allocate new validation and training trials
new_train, new_val = train_test_split(
    remaining,
    test_size=TARGET_COUNTS["val"] - len(splits["val"]),
    stratify=[get_label(f) for f in remaining],
    random_state=42
)

splits["train"].extend(new_train)
splits["val"].extend(new_val)
splits["test"].extend(new_test)

assert all(
    len(splits[s]) == TARGET_COUNTS[s]
    for s in splits
)

# Save the new split without modifying the old one
NEW_SPLIT.mkdir(exist_ok=False)

for split, trial_files in splits.items():
    folder = NEW_SPLIT / split
    folder.mkdir()

    for file in trial_files:
        shutil.copy2(file, folder / file.name)

    print(
        split,
        len(trial_files),
        dict(Counter(get_label(f) for f in trial_files))
    )