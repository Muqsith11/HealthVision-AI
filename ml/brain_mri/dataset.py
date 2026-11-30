import hashlib
import random
from pathlib import Path

import timm
import torch
from PIL import Image
from timm.data import resolve_data_config
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

DATA_DIR = Path("datasets/brain_mri")
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def list_split(split_dir, exclude_hashes=frozenset()):
    """Return ([(path, label), ...], set_of_hashes) for one split.
    Skips exact duplicates and any file whose hash is in exclude_hashes."""
    seen, items, removed = set(), [], 0
    for label, cls in enumerate(CLASSES):
        for path in sorted((split_dir / cls).glob("*.jpg")):
            h = md5(path)
            if h in seen or h in exclude_hashes:
                removed += 1
                continue
            seen.add(h)
            items.append((path, label))
    print(f"{split_dir.name}: kept {len(items)}, removed {removed} duplicates")
    return items, seen


def split_train_val(items, val_fraction=0.15, seed=42):
    """Stratified split: the same fraction of every class goes to validation."""
    rng = random.Random(seed)
    train, val = [], []
    for label in range(len(CLASSES)):
        group = [it for it in items if it[1] == label]
        rng.shuffle(group)
        n_val = int(len(group) * val_fraction)
        val += group[:n_val]
        train += group[n_val:]
    return train, val


def get_mean_std():
    """Read the normalization values the pretrained ViT-B/16 expects."""
    model = timm.create_model("vit_base_patch16_224", pretrained=False)
    config = resolve_data_config({}, model=model)
    return config["mean"], config["std"]


class BrainMRIDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        image = Image.open(path).convert("RGB")  # some MRI jpgs are grayscale
        return self.transform(image), label


def get_dataloaders(batch_size=32, num_workers=0, seed=42):
    mean, std = get_mean_std()

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    # Testing first, so we can make sure no Training image also appears in it
    test_items, test_hashes = list_split(DATA_DIR / "Testing")
    trainval_items, _ = list_split(DATA_DIR / "Training", exclude_hashes=test_hashes)
    train_items, val_items = split_train_val(trainval_items, seed=seed)

    train_ds = BrainMRIDataset(train_items, train_tf)
    val_ds = BrainMRIDataset(val_items, eval_tf)
    test_ds = BrainMRIDataset(test_items, eval_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloaders()
    print(f"train: {len(train_loader.dataset)}  val: {len(val_loader.dataset)}  test: {len(test_loader.dataset)}")
    images, labels = next(iter(train_loader))
    print("batch shape:", tuple(images.shape), "| labels:", labels[:8].tolist())