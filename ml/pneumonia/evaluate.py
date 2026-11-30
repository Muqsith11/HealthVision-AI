import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw plots to files, no window needed
import matplotlib.pyplot as plt
import timm
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

import dataset
from dataset import CLASSES, get_dataloaders


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", default="datasets/pneumonia/chest_xray")
    parser.add_argument("--out-dir", default="ml/pneumonia/results")
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("Using device:", device)

    dataset.DATA_DIR = Path(args.data_dir)
    _, _, test_loader = get_dataloaders(batch_size=64)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']} "
          f"(validation balanced acc {checkpoint['val_balanced_acc']:.3f})")

    model = timm.create_model("vit_base_patch16_224", pretrained=False,
                              num_classes=len(CLASSES))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            preds = model(images.to(device)).argmax(dim=1).cpu()
            y_true += labels.tolist()
            y_pred += preds.tolist()

    report = classification_report(y_true, y_pred, target_names=CLASSES, digits=3)
    matrix = confusion_matrix(y_true, y_pred)
    accuracy = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)

    print(f"\nTest accuracy: {accuracy:.4f} ({len(y_true)} images)\n")
    print(report)
    print("Confusion matrix (rows = true class, columns = predicted):")
    print(matrix)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "test_report.txt").write_text(
        f"Test accuracy: {accuracy:.4f} ({len(y_true)} images)\n\n{report}\n{matrix}\n")
    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay(matrix, display_labels=CLASSES).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Pneumonia - test set confusion matrix")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    print(f"\nSaved report and confusion matrix to {out_dir}")


if __name__ == "__main__":
    main()