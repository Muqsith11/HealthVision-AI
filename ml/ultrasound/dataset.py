import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import timm
from PIL import Image
from timm.data import resolve_data_config
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

DATA_DIR = Path("datasets/ultrasound/curated_busi")
CLASSES = ["benign", "malignant", "normal"]
LINK_THRESHOLD = 0.90  # same-class images at least this similar are kept together


def label_of(path):
    return CLASSES.index(path.name.split("_")[0])


def _vector(path):
    """32x32 grayscale, centred and scaled to unit length."""
    with Image.open(path) as im:
        small = im.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    a = np.asarray(small, dtype=np.float32).ravel()
    a = a - a.mean()
    norm = np.linalg.norm(a)
    return a / norm if norm > 0 else a


def find_clusters(paths):
    """Group near-identical images (same class, correlation >= LINK_THRESHOLD)."""
    X = np.stack([_vector(p) for p in paths])
    C = X @ X.T
    labels = [label_of(p) for p in paths]
    parent = list(range(len(paths)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(len(paths)):
        for j in range(i + 1, len(paths)):
            if labels[i] == labels[j] and C[i, j] >= LINK_THRESHOLD:
                parent[find(i)] = find(j)

    clusters = defaultdict(list)
    for i, p in enumerate(paths):
        clusters[find(i)].append(p)
    return sorted(clusters.values(), key=lambda c: c[0].name)


def split_by_cluster(clusters, val_fraction=0.15, test_fraction=0.15, seed=42):
    """Move whole clusters into train/val/test, separately within each class."""
    rng = random.Random(seed)
    train, val, test = [], [], []
    for label in range(len(CLASSES)):
        group = [c for c in clusters if label_of(c[0]) == label]
        rng.shuffle(group)
        total = sum(len(c) for c in group)
        n_test = n_val = 0
        for cluster in group:
            items = [(p, label) for p in cluster]
            if n_test < test_fraction * total:
                test += items
                n_test += len(cluster)
            elif n_val < val_fraction * total:
                val += items
                n_val += len(cluster)
            else:
                train += items
    return train, val, test


def class_weights(items):
    """Inverse-frequency weights."""
    counts = [sum(1 for _, l in items if l == c) for c in range(len(CLASSES))]
    total = sum(counts)
    return [total / (len(CLASSES) * c) for c in counts]


def get_mean_std():
    model = timm.create_model("vit_base_patch16_224", pretrained=False)
    config = resolve_data_config({}, model=model)
    return config["mean"], config["std"]


class UltrasoundDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        return self.transform(Image.open(path).convert("RGB")), label  # grayscale -> 3 channels


def get_dataloaders(batch_size=32, num_workers=0, seed=42):
    mean, std = get_mean_std()

    # No vertical flip: the top of an ultrasound image is the skin surface.
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),  # the images are square, so nothing is distorted
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    paths = sorted((DATA_DIR / "images").glob("*.png"))
    train_items, val_items, test_items = split_by_cluster(find_clusters(paths), seed=seed)

    train_loader = DataLoader(UltrasoundDataset(train_items, train_tf), batch_size=batch_size,
                              shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(UltrasoundDataset(val_items, eval_tf), batch_size=batch_size,
                            shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(UltrasoundDataset(test_items, eval_tf), batch_size=batch_size,
                             shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    paths = sorted((DATA_DIR / "images").glob("*.png"))
    clusters = find_clusters(paths)
    grouped = [c for c in clusters if len(c) > 1]
    print(f"{len(paths)} images in {len(clusters)} clusters "
          f"({len(grouped)} clusters with more than one image, largest has "
          f"{max(len(c) for c in clusters)} images)\n")

    train_loader, val_loader, test_loader = get_dataloaders()
    loaders = [("train", train_loader), ("val", val_loader), ("test", test_loader)]

    print(f"{'class':10s}" + "".join(f"{name:>8s}" for name, _ in loaders))
    for label, cls in enumerate(CLASSES):
        counts = [sum(1 for _, l in loader.dataset.items if l == label) for _, loader in loaders]
        print(f"{cls:10s}" + "".join(f"{c:8d}" for c in counts))

    split_of = {p.name: name for name, loader in loaders for p, _ in loader.dataset.items}
    spread = sum(len({split_of[p.name] for p in c}) > 1 for c in clusters)
    print("\nClusters spread over more than one split:", spread)
    print("Class weights (train):", [round(w, 2) for w in class_weights(train_loader.dataset.items)])

    images, labels = next(iter(train_loader))
    print("batch shape:", tuple(images.shape), "| labels:", labels[:8].tolist())