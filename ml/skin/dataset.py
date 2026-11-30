import csv
import hashlib
import random
from collections import defaultdict
from pathlib import Path

import timm
from PIL import Image
from timm.data import resolve_data_config
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

DATA_DIR = Path("datasets/skin_small")
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def load_records():
    """Return [(path, label, lesion_id), ...] with exact duplicate images removed."""
    with open(DATA_DIR / "HAM10000_metadata.csv") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["image_id"])
    seen, records, removed = set(), [], 0
    for r in rows:
        path = DATA_DIR / "images" / f"{r['image_id']}.jpg"
        h = md5(path)
        if h in seen:
            removed += 1
            continue
        seen.add(h)
        records.append((path, CLASSES.index(r["dx"]), r["lesion_id"]))
    print(f"kept {len(records)} images, removed {removed} duplicates")
    return records


def split_by_lesion(records, val_fraction=0.15, test_fraction=0.15, seed=42):
    """Move whole lesions into train/val/test, separately within each class."""
    rng = random.Random(seed)
    by_lesion = defaultdict(list)
    for rec in records:
        by_lesion[rec[2]].append(rec)
    lesions_of_class = defaultdict(list)
    for lesion, recs in by_lesion.items():
        lesions_of_class[recs[0][1]].append(lesion)

    train, val, test = [], [], []
    for label in range(len(CLASSES)):
        lesions = sorted(lesions_of_class[label])
        rng.shuffle(lesions)
        n_test = max(1, round(len(lesions) * test_fraction))
        n_val = max(1, round(len(lesions) * val_fraction))
        for i, lesion in enumerate(lesions):
            target = test if i < n_test else val if i < n_test + n_val else train
            target += by_lesion[lesion]
    return train, val, test


def class_weights(items):
    """Softened inverse-frequency weights (square root of the plain inverse)."""
    counts = [sum(1 for it in items if it[1] == c) for c in range(len(CLASSES))]
    total = sum(counts)
    return [(total / (len(CLASSES) * c)) ** 0.5 for c in counts]


def get_mean_std():
    model = timm.create_model("vit_base_patch16_224", pretrained=False)
    config = resolve_data_config({}, model=model)
    return config["mean"], config["std"]


class SkinDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label, _ = self.items[i]
        return self.transform(Image.open(path).convert("RGB")), label


def get_dataloaders(batch_size=32, num_workers=0, seed=42):
    mean, std = get_mean_std()

    # Dermatoscope images have no "up": flips and rotations are fine.
    # Only mild colour changes, because lesion colour is a diagnostic clue.
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_items, val_items, test_items = split_by_lesion(load_records(), seed=seed)
    train_loader = DataLoader(SkinDataset(train_items, train_tf), batch_size=batch_size,
                              shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(SkinDataset(val_items, eval_tf), batch_size=batch_size,
                            shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(SkinDataset(test_items, eval_tf), batch_size=batch_size,
                             shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloaders()
    loaders = [("train", train_loader), ("val", val_loader), ("test", test_loader)]

    print(f"\n{'class':6s}" + "".join(f"{name:>20s}" for name, _ in loaders))
    for label, cls in enumerate(CLASSES):
        cells = []
        for _, loader in loaders:
            items = [it for it in loader.dataset.items if it[1] == label]
            cells.append(f"{len(items)} img / {len({it[2] for it in items})} les")
        print(f"{cls:6s}" + "".join(f"{c:>20s}" for c in cells))

    lesions = [{it[2] for it in loader.dataset.items} for _, loader in loaders]
    print("\nLesions shared train&val / train&test / val&test:",
          len(lesions[0] & lesions[1]), len(lesions[0] & lesions[2]), len(lesions[1] & lesions[2]))
    print("Class weights (train):", [round(w, 2) for w in class_weights(train_loader.dataset.items)])

    images, labels = next(iter(train_loader))
    print("batch shape:", tuple(images.shape), "| labels:", labels[:8].tolist())