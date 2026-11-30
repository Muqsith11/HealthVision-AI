import argparse
import random
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import timm
import torch
from PIL import Image

import dataset
from dataset import CLASSES, get_dataloaders


def describe(name, paths):
    sizes = Counter(Image.open(p).size for p in paths)
    avg_kb = sum(p.stat().st_size for p in paths) / len(paths) / 1024
    print(f"\n{name}: {len(paths)} images, average file size {avg_kb:.1f} KB")
    for (w, h), count in sizes.most_common(4):
        print(f"   {w}x{h}: {count} images")


def draw_row_block(fig, axes, samples, title_fn):
    for ax, (path, pred) in zip(axes, samples):
        ax.imshow(Image.open(path).convert("RGB"))
        ax.set_title(title_fn(pred), fontsize=8)
        ax.axis("off")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", default="datasets/brain_mri")
    parser.add_argument("--out-dir", default="ml/brain_mri/results")
    parser.add_argument("--n", type=int, default=12)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset.DATA_DIR = Path(args.data_dir)
    _, _, test_loader = get_dataloaders(batch_size=64)
    items = test_loader.dataset.items  # same order as the (unshuffled) loader

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = timm.create_model("vit_base_patch16_224", pretrained=False,
                              num_classes=len(CLASSES))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    preds = []
    with torch.no_grad():
        for images, _ in test_loader:
            preds += model(images.to(device)).argmax(dim=1).cpu().tolist()

    glioma = CLASSES.index("glioma")
    missed = [(p, CLASSES[pred]) for (p, label), pred in zip(items, preds)
              if label == glioma and pred != glioma]
    found = [(p, "glioma") for (p, label), pred in zip(items, preds)
             if label == glioma and pred == glioma]
    print(f"Test gliomas: {len(missed) + len(found)} | found: {len(found)} | missed: {len(missed)}")

    describe("Missed gliomas", [p for p, _ in missed])
    describe("Found gliomas", [p for p, _ in found])

    rng = random.Random(0)
    n = min(args.n, len(missed), len(found))
    missed_sample = rng.sample(missed, n)
    found_sample = rng.sample(found, n)

    cols = 6
    rows_each = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows_each * 2, cols, figsize=(cols * 2.2, rows_each * 2 * 2.4))
    axes = axes.flatten()
    for ax in axes:
        ax.axis("off")
    draw_row_block(fig, axes[:rows_each * cols], missed_sample, lambda p: f"MISSED -> {p}")
    draw_row_block(fig, axes[rows_each * cols:], found_sample, lambda p: "found: glioma")
    fig.suptitle("Test gliomas: missed (top) vs correctly found (bottom), random samples")
    fig.tight_layout()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "glioma_errors.png", dpi=130)
    print(f"\nSaved contact sheet to {out_dir / 'glioma_errors.png'}")


if __name__ == "__main__":
    main()