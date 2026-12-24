import numpy as np
import torch

from torch import nn
from torch.utils.data import DataLoader, ConcatDataset, Subset
from sklearn.model_selection import StratifiedKFold, train_test_split

from dataset import IntentDataset, DATA_DIR
from model import IntentLSTM
from train import evaluate


SECONDS = (2.0, 2.5, 3.0, 4.0, 6.0)
MODES = ("basic", "full")

SEED = 42
EPOCHS = 100
PATIENCE = 15

DEVICE = torch.device("cpu")


def calculate_normalization(dataset):
    all_x = torch.stack([x for x, _ in dataset])

    mean = all_x.mean(dim=(0, 1))

    std = all_x.std(
        dim=(0, 1),
        unbiased=False
    ).clamp_min(1e-5)

    return mean, std


def create_model(input_size):
    torch.manual_seed(SEED)

    model = IntentLSTM(
        input_size=input_size,
        hidden_size=16,
        dropout=0.3
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-4
    )

    return model, optimizer


def train_epoch(model, optimizer, loader, mean, std):

    model.train()
    criterion = nn.CrossEntropyLoss()

    for x, y in loader:

        x = (x.to(DEVICE) - mean) / std
        y = y.to(DEVICE)

        optimizer.zero_grad()

        logits = model(x)
        loss = criterion(logits, y)

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()


def train_fold(dataset, train_idx, val_idx):

    labels = np.array([
        label for _, label in dataset
    ])

    # =====================================
    # STAGE 1: FIND BEST EPOCH COUNT
    # =====================================

    fit_idx, early_stop_idx = train_test_split(
        train_idx,
        test_size=0.2,
        stratify=labels[train_idx],
        random_state=SEED
    )

    fit_data = Subset(dataset, fit_idx)
    early_stop_data = Subset(dataset, early_stop_idx)
    val_data = Subset(dataset, val_idx)

    mean, std = calculate_normalization(fit_data)

    train_loader = DataLoader(
        fit_data,
        batch_size=16,
        shuffle=True
    )

    early_stop_loader = DataLoader(
        early_stop_data,
        batch_size=16
    )

    val_loader = DataLoader(
        val_data,
        batch_size=16
    )

    input_size = len(mean)

    model, optimizer = create_model(input_size)

    best_loss = float("inf")
    best_epoch = 0
    wait = 0

    for epoch in range(1, EPOCHS + 1):

        train_epoch(
            model,
            optimizer,
            train_loader,
            mean,
            std
        )

        loss, accuracy = evaluate(
            model,
            early_stop_loader,
            mean,
            std,
            DEVICE
        )

        if loss < best_loss - 1e-4:

            best_loss = loss
            best_epoch = epoch
            wait = 0

        else:
            wait += 1

        if wait >= PATIENCE:
            break

    if best_epoch == 0:
        raise RuntimeError("No valid training epoch found")

    # =====================================
    # STAGE 2: RETRAIN ON ALL 180 TRIALS
    # =====================================

    full_train_data = Subset(dataset, train_idx)

    mean, std = calculate_normalization(
        full_train_data
    )

    train_loader = DataLoader(
        full_train_data,
        batch_size=16,
        shuffle=True
    )

    # Initialize a fresh model
    model, optimizer = create_model(input_size)

    # Train using the selected epoch count
    for _ in range(best_epoch):

        train_epoch(
            model,
            optimizer,
            train_loader,
            mean,
            std
        )

    # =====================================
    # STAGE 3: EVALUATE ON UNSEEN FOLD
    # =====================================

    loss, accuracy = evaluate(
        model,
        val_loader,
        mean,
        std,
        DEVICE
    )

    return loss, accuracy, best_epoch


def main():

    torch.set_num_threads(2)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED
    )

    reference_labels = None

    for seconds in SECONDS:
        for mode in MODES:

            dataset = ConcatDataset([
                IntentDataset(
                    DATA_DIR / "train",
                    seconds,
                    mode
                ),
                IntentDataset(
                    DATA_DIR / "val",
                    seconds,
                    mode
                )
            ])

            labels = np.array([
                label for _, label in dataset
            ])

            # Verify consistent trial ordering
            if reference_labels is None:
                reference_labels = labels.copy()
            else:
                assert np.array_equal(
                    labels, reference_labels
                )

            accuracies = []
            losses = []
            epochs = []

            print(f"\nLSTM | {mode} | {seconds}s")

            for fold, (train_idx, val_idx) in enumerate(
                cv.split(np.zeros(len(labels)), labels),
                start=1
            ):

                loss, accuracy, best_epoch = train_fold(
                    dataset,
                    train_idx,
                    val_idx
                )

                accuracies.append(accuracy)
                losses.append(loss)
                epochs.append(best_epoch)

                print(
                    f"Fold {fold}: "
                    f"Epochs = {best_epoch} | "
                    f"Accuracy = {accuracy:.1%} | "
                    f"Loss = {loss:.4f}"
                )

            print(
                f"Mean accuracy: "
                f"{np.mean(accuracies):.1%}"
                f" +/- {np.std(accuracies):.1%}"
            )

            print(f"Mean loss: {np.mean(losses):.4f}")

            print(f"Mean selected epochs: {np.mean(epochs):.1f}")

    print("\nFinal test dataset was NOT used.")


if __name__ == "__main__":
    main()