import argparse
import time
from pathlib import Path

import timm
import torch
import torch.nn as nn

import dataset
from dataset import CLASSES, class_weights, get_dataloaders


def run_epoch(model, loader, criterion, device, optimizer=None, max_batches=None):
    """One pass over a loader. Trains if an optimizer is given, else just evaluates.
    Returns (loss, accuracy, per-class recall)."""
    training = optimizer is not None
    model.train(training)
    n = len(CLASSES)
    total_loss, seen = 0.0, 0
    correct, total = [0] * n, [0] * n
    with torch.set_grad_enabled(training):
        for i, (images, labels) in enumerate(loader):
            if max_batches and i >= max_batches:
                break
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            seen += labels.size(0)
            preds = outputs.argmax(dim=1)
            for c in range(n):
                mask = labels == c
                total[c] += mask.sum().item()
                correct[c] += (preds[mask] == c).sum().item()
    recalls = [correct[c] / total[c] if total[c] else 0.0 for c in range(n)]
    return total_loss / seen, sum(correct) / sum(total), recalls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-batches", type=int, default=None,
                        help="limit batches per epoch (for quick tests)")
    parser.add_argument("--data-dir", default="datasets/ultrasound/curated_busi")
    parser.add_argument("--out-dir", default="ml/ultrasound/weights")
    args = parser.parse_args()

    torch.manual_seed(42)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("Using device:", device)

    dataset.DATA_DIR = Path(args.data_dir)
    train_loader, val_loader, _ = get_dataloaders(batch_size=args.batch_size)

    weights = torch.tensor(class_weights(train_loader.dataset.items), dtype=torch.float32)
    print("Classes:", CLASSES)
    print("Class weights:", [round(w, 2) for w in weights.tolist()])
    print(f"Train {len(train_loader.dataset)} | val {len(val_loader.dataset)} images")

    model = timm.create_model("vit_base_patch16_224", pretrained=True,
                              num_classes=len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_bal_acc = -1.0

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss, train_acc, _ = run_epoch(model, train_loader, criterion, device,
                                             optimizer, args.max_batches)
        val_loss, val_acc, val_recalls = run_epoch(model, val_loader, criterion, device,
                                                   max_batches=args.max_batches)
        scheduler.step()
        bal_acc = sum(val_recalls) / len(val_recalls)
        recall_text = " ".join(f"{c} {r:.2f}" for c, r in zip(CLASSES, val_recalls))
        print(f"Epoch {epoch}/{args.epochs} | "
              f"train loss {train_loss:.4f} acc {train_acc:.3f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.3f} | balanced {bal_acc:.3f} | "
              f"{time.time() - start:.0f}s\n   recall: {recall_text}")

        if bal_acc > best_bal_acc:
            best_bal_acc = bal_acc
            torch.save({"model_state": model.state_dict(),
                        "classes": CLASSES,
                        "val_acc": val_acc,
                        "val_balanced_acc": bal_acc,
                        "epoch": epoch}, out_dir / "best.pt")
            print(f"  saved new best checkpoint (balanced val acc {bal_acc:.3f})")


if __name__ == "__main__":
    main()