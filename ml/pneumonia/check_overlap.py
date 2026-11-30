from collections import defaultdict
from pathlib import Path

DATA_DIR = Path("datasets/pneumonia/chest_xray")


def pneumonia_types(split):
    """personNNN -> set of illness types ('bacteria' / 'virus') seen in that split."""
    out = defaultdict(set)
    for path in (DATA_DIR / split / "PNEUMONIA").glob("*.jp*g"):
        parts = path.stem.split("_")
        out[parts[0]].add(parts[1])
    return out


train, test = pneumonia_types("train"), pneumonia_types("test")
shared = sorted(set(train) & set(test))
match = [p for p in shared if train[p] & test[p]]
conflict = [p for p in shared if not (train[p] & test[p])]

print(f"Pneumonia IDs in both train and test: {len(shared)}")
print(f"  same illness type in both:      {len(match)}  ({len(match) / len(shared):.0%})")
print(f"  different illness type:         {len(conflict)}  ({len(conflict) / len(shared):.0%})")
print("Examples of different types:",
      [(p, sorted(train[p]), sorted(test[p])) for p in conflict[:5]])
