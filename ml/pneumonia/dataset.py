import hashlib
import random
import re
from collections import defaultdict
from pathlib import Path

import timm
from PIL import Image
from timm.data import resolve_data_config
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

DATA_DIR = Path("datasets/pneumonia/chest_xray")
CLASSES = ["NORMAL", "PNEUMONIA"]


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def patient_id(path):
    """personNNN_bacteria_NNNN.jpeg -> personNNN ; IM-NNNN-NNNN.jpeg -> IM-NNNN"""
    name = path.stem
    if name.startswith("person"):
        return name.split("_")[0]
    match = re.search(r"((?:NORMAL2-)?IM-\d+)", name)
    return match.group(1) if match else name


def list_images(splits, exclude_hashes=frozenset()):
    """Return ([(path, label), ...], set_of_hashes) for the given split folders.
    Skips exact duplicates and any file whose hash is in exclude_hashes."""
    seen, items, removed = set(), [], 0
    for split in splits:
        for label, cls in enumerate(CLASSES):
            for path in sorted((DATA_DIR / split / cls).glob("*.jp*g")):
                h = md5(path)
                if h in seen or h in exclude_hashes:
                    removed += 1
                    continue
                seen.add(h)
                items.append((path, label))
    print(f"{'+'.join(splits)}: kept {len(items)}, removed {removed} duplicates")
    return items, seen


def split_by_patient(items, val_fraction=0.15, seed=42):
    """Hold out whole patients (per class) until ~val_fraction of the images is reached."""
    rng = random.Random(seed)
    train, val = [], []
    for label in range(len(CLASSES)):
        by_patient = defaultdict(list)
        for item in items:
            if item[1] == label:
                by_patient[patient_id(item[0])].append(item)
        patients = sorted(by_patient)
        rng.shuffle(patients)
        target = val_fraction * sum(len(v) for v in by_patient.values())
        n_val = 0
        for p in patients:
            if n_val < target:
                val += by_patient[p]
                n_val += len(by_patient[p])
            else:
                train += by_patient[p]
    return train, val


def class_weights(items):
    """Weight each class inversely to how common it is (for the loss function)."""
    counts = [sum(1 for _, l in items if l == c) for c in range(len(CLASSES))]
    total = sum(counts)
    return [total / (len(CLASSES) * c) for c in counts]


def get_mean_std():
    model = timm.create_model("vit_base_patch16_224", pretrained=False)
    config = resolve_data_config({}, model=model)
    return config["mean"], config["std"]


class ChestXrayDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        image = Image.open(path).convert("RGB")  # X-rays are grayscale; ViT wants 3 channels
        return self.transform(image), label


def get_dataloaders(batch_size=32, num_workers=0, seed=42):
    mean, std = get_mean_std()

    # No horizontal flip: it would swap the side the heart is on
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    test_items, test_hashes = list_images(["test"])
    pool_items, _ = list_images(["train", "val"], exclude_hashes=test_hashes)
    train_items, val_items = split_by_patient(pool_items, seed=seed)

    train_loader = DataLoader(ChestXrayDataset(train_items, train_tf), batch_size=batch_size,
                              shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(ChestXrayDataset(val_items, eval_tf), batch_size=batch_size,
                            shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(ChestXrayDataset(test_items, eval_tf), batch_size=batch_size,
                             shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloaders()
    for name, loader in [("train", train_loader), ("val", val_loader), ("test", test_loader)]:
        items = loader.dataset.items
        counts = [sum(1 for _, l in items if l == c) for c in range(len(CLASSES))]
        print(f"{name:5s} {len(items):5d} images | NORMAL {counts[0]}, PNEUMONIA {counts[1]}")

    train_patients = {patient_id(p) for p, _ in train_loader.dataset.items}
    val_patients = {patient_id(p) for p, _ in val_loader.dataset.items}
    print("Patients shared between train and val:", len(train_patients & val_patients))
    print("Class weights (train):", [round(w, 2) for w in class_weights(train_loader.dataset.items)])

    images, labels = next(iter(train_loader))
    print("batch shape:", tuple(images.shape), "| labels:", labels[:8].tolist())