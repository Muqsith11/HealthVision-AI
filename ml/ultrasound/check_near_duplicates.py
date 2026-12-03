from pathlib import Path

import numpy as np
from PIL import Image

DATA_DIR = Path("datasets/ultrasound/curated_busi/images")
paths = sorted(DATA_DIR.glob("*.png"))
labels = np.array([p.name.split("_")[0] for p in paths])


def vector(path):
    """32x32 grayscale, centred and scaled to unit length."""
    with Image.open(path) as im:
        small = im.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    a = np.asarray(small, dtype=np.float32).ravel()
    a = a - a.mean()
    norm = np.linalg.norm(a)
    return a / norm if norm > 0 else a


X = np.stack([vector(p) for p in paths])  # one unit-length row per image
C = X @ X.T                               # correlation between every pair of images
i, j = np.triu_indices(len(paths), k=1)   # each pair once
scores = C[i, j]
same_class = labels[i] == labels[j]

print(f"Images: {len(paths)} | pairs compared: {len(scores)}")
print(f"Typical (median) pair correlation: {np.median(scores):.2f}")
print("\nPairs at or above each threshold (total / across classes):")
for t in (0.90, 0.95, 0.98, 0.99):
    mask = scores >= t
    print(f"  >= {t:.2f}: {int(mask.sum()):4d} / {int((mask & ~same_class).sum()):4d}")

print("\nTop 8 most similar pairs:")
for k in np.argsort(-scores)[:8]:
    print(f"  {scores[k]:.3f}  {paths[i[k]].name}  <->  {paths[j[k]].name}")