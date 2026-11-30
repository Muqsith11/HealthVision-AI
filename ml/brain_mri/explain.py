import argparse
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

import dataset
from dataset import CLASSES, get_dataloaders


def reshape_transform(tensor, height=14, width=14):
    """Drop the [CLS] token and lay the 196 patch tokens out as a 14x14 grid."""
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
    return result.permute(0, 3, 1, 2)  # (batch, channels, height, width)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", default="datasets/brain_mri")
    parser.add_argument("--out-dir", default="ml/brain_mri/results")
    parser.add_argument("--n", type=int, default=5, help="images per group")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset.DATA_DIR = Path(args.data_dir)
    _, _, test_loader = get_dataloaders(batch_size=64)
    test_ds = test_loader.dataset
    items = test_ds.items

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = timm.create_model("vit_base_patch16_224", pretrained=False,
                              num_classes=len(CLASSES))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    # Predict every test image so we know which gliomas were missed
    preds = []
    with torch.no_grad():
        for images, _ in test_loader:
            preds += model(images.to(device)).argmax(dim=1).cpu().tolist()

    glioma = CLASSES.index("glioma")
    missed = [i for i, (_, label) in enumerate(items) if label == glioma and preds[i] != glioma]
    found = [i for i, (_, label) in enumerate(items) if label == glioma and preds[i] == glioma]
    rng = random.Random(0)
    n = min(args.n, len(missed), len(found))
    groups = [("missed", rng.sample(missed, n)), ("found", rng.sample(found, n))]

    # Grad-CAM on the last transformer block
    cam = GradCAM(model=model,
                  target_layers=[model.blocks[-1].norm1],
                  reshape_transform=reshape_transform)

    fig, axes = plt.subplots(4, n, figsize=(n * 2.4, 4 * 2.6))
    for ax in axes.flatten():
        ax.axis("off")

    for g, (name, indices) in enumerate(groups):
        for col, i in enumerate(indices):
            path, _ = items[i]
            tensor = test_ds.transform(Image.open(path).convert("RGB")).unsqueeze(0).to(device)

            with torch.no_grad():
                probs = model(tensor).softmax(dim=1)[0]
            pred = int(probs.argmax())

            # Explain the class the model actually predicted
            heat = cam(input_tensor=tensor, targets=[ClassifierOutputTarget(pred)])[0]
            rgb = np.asarray(Image.open(path).convert("RGB").resize((224, 224)),
                             dtype=np.float32) / 255
            overlay = show_cam_on_image(rgb, heat, use_rgb=True)

            axes[2 * g][col].imshow(rgb)
            axes[2 * g][col].set_title(
                f"{name.upper()}\ntrue: glioma\npred: {CLASSES[pred]} ({probs[pred]:.0%})",
                fontsize=8)
            axes[2 * g + 1][col].imshow(overlay)

    fig.suptitle("Grad-CAM on the predicted class: missed gliomas (top) vs found gliomas (bottom)")
    fig.tight_layout()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "gradcam_glioma.png", dpi=130)
    print(f"Saved heatmaps to {out_dir / 'gradcam_glioma.png'}")


if __name__ == "__main__":
    main()