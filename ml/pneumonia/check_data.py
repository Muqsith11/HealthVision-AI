import hashlib
import re
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path("datasets/pneumonia/chest_xray")
SPLITS = ["train", "test", "val"]
LABELS = ["NORMAL", "PNEUMONIA"]


def patient_id(path):
    """Guess the patient from the filename.
    personNNN_bacteria_NNNN.jpeg -> personNNN ; IM-NNNN-NNNN.jpeg -> IM-NNNN"""
    name = path.stem
    if name.startswith("person"):
        return name.split("_")[0]
    match = re.search(r"((?:NORMAL2-)?IM-\d+)", name)
    return match.group(1) if match else name


records = []  # (split, label, patient, md5, path)
for split in SPLITS:
    for label in LABELS:
        for path in sorted((DATA_DIR / split / label).glob("*.jp*g")):
            md5 = hashlib.md5(path.read_bytes()).hexdigest()
            records.append((split, label, patient_id(path), md5, path))

print(f"Total images: {len(records)}\n")

# 1. Counts per split and class
print("Images / unique patients per split:")
for split in SPLITS:
    for label in LABELS:
        rows = [r for r in records if r[0] == split and r[1] == label]
        print(f"  {split:5s} {label:10s} {len(rows):5d} images, {len({r[2] for r in rows}):5d} patients")

per_patient = defaultdict(int)
for r in records:
    per_patient[(r[0], r[2])] += 1
print(f"\nMost images from one patient in one split: {max(per_patient.values())}")

# 2. Exact duplicate images
by_hash = defaultdict(list)
for r in records:
    by_hash[r[3]].append(r)
dupes = [g for g in by_hash.values() if len(g) > 1]
cross = [g for g in dupes if len({r[0] for r in g}) > 1]
print(f"\nExact-duplicate groups: {len(dupes)}  (across splits: {len(cross)})")
for g in cross[:5]:
    print("  e.g.", [f"{r[0]}/{r[1]}/{r[4].name}" for r in g])

# 3. Patient overlap between splits (the leakage that matters)
patients = {s: {r[2] for r in records if r[0] == s} for s in SPLITS}
print("\nPatients appearing in more than one split:")
for a, b in [("train", "test"), ("train", "val"), ("test", "val")]:
    shared = patients[a] & patients[b]
    print(f"  {a} & {b}: {len(shared)}", sorted(shared)[:5] if shared else "")