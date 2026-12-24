import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import IntentDataset, DATA_DIR, LABELS
from model import IntentLSTM


def evaluate(model, loader, mean, std, device):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for x, y in loader:
            x = (x.to(device) - mean) / std
            y = y.to(device)

            logits = model(x)
            loss = criterion(logits, y)

            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)

    return loss_sum / total, correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["basic", "full"],
        default="basic"
    )
    parser.add_argument(
        "--seconds",
        type=float,
        choices=[2.0, 2.5, 3.0, 4.0, 5.0, 6.0],
        default=3.0
    )
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    train_data = IntentDataset(
        DATA_DIR / "train",
        seconds=args.seconds,
        mode=args.mode
    )

    val_data = IntentDataset(
        DATA_DIR / "val",
        seconds=args.seconds,
        mode=args.mode
    )

    # Normalize using training data ONLY
    all_x = torch.stack([x for x, _ in train_data])
    mean = all_x.mean(dim=(0, 1)).to(device)
    std = all_x.std(
        dim=(0, 1), unbiased=False
    ).clamp_min(1e-5).to(device)

    train_loader = DataLoader(
        train_data,
        batch_size=16,
        shuffle=True
    )

    val_loader = DataLoader(
        val_data,
        batch_size=16,
        shuffle=False
    )

    input_size = all_x.shape[-1]

    model = IntentLSTM(
        input_size=input_size,
        hidden_size=16,
        dropout=0.3
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-4
    )

    criterion = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    patience = 15
    wait = 0

    output = Path("checkpoints_v2_regularized")
    output.mkdir(exist_ok=True)
    checkpoint = output / (
        f"lstm_{args.mode}_{args.seconds:.1f}s.pt"
    )

    print(f"Device: {device}")
    print(f"Mode: {args.mode}")
    print(f"Observation: {args.seconds}s")
    print(f"Input features: {input_size}")
    print(f"Training trials: {len(train_data)}")
    print(f"Validation trials: {len(val_data)}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_correct = 0
        train_total = 0

        for x, y in train_loader:
            x = (x.to(device) - mean) / std
            y = y.to(device)

            optimizer.zero_grad()

            logits = model(x)
            loss = criterion(logits, y)

            loss.backward()
            nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )
            optimizer.step()

            train_correct += (
                logits.argmax(1) == y
            ).sum().item()
            train_total += len(y)

        train_acc = train_correct / train_total

        val_loss, val_acc = evaluate(
            model, val_loader, mean, std, device
        )

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            wait = 0

            torch.save({
                "model_state": model.state_dict(),
                "mode": args.mode,
                "seconds": args.seconds,
                "input_size": input_size,
                "hidden_size": 16,
                "dropout": 0.3,
                "mean": mean.cpu(),
                "std": std.cpu(),
                "labels": LABELS
            }, checkpoint)
        else:
            wait += 1

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"Epoch {epoch:3d} | "
                f"Train: {train_acc:.1%} | "
                f"Val: {val_acc:.1%} | "
                f"Val loss: {val_loss:.4f}"
            )

        if wait >= patience:
            print("Early stopping")
            break

    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Saved model: {checkpoint}")


if __name__ == "__main__":
    main()
