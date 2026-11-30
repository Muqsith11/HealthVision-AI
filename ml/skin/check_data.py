import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

DATA_DIR = Path("datasets/skin")
FOLDERS = ["HAM10000_images_part_1", "HAM10000_images_part_2"]

# 1. Match metadata rows to image files
paths = {}
for folder in FOLDERS:
    for p in (DATA_DIR / folder).glob("*.jpg"):
        paths[p.stem] = p
with open(DATA_DIR / "HAM10000_metadata.csv") as f:
    rows = list(csv.DictReader(f))

print(f"Image files: {len(paths)} | metadata rows: {len(rows)}")
print(f"Rows without an image file: {sum(r['image_id'] not in paths for r in rows)}")
print(f"Image files without a metadata row: {len(set(paths) - {r['image_id'] for r in rows})}")

# 2. Images and unique lesions per class
dx_of = {r["image_id"]: r["dx"] for r in rows}
images_per_class = Counter(r["dx"] for r in rows)
lesions_per_class = defaultdict(set)
for r in rows:
    lesions_per_class[r["dx"]].add(r["lesion_id"])

print("\nClass   images  lesions")
for dx, n in images_per_class.most_common():
    print(f"  {dx:6s} {n:6d} {len(lesions_per_class[dx]):7d}")

# 3. Images per lesion
per_lesion = Counter(r["lesion_id"] for r in rows)
print(f"\nUnique lesions: {len(per_lesion)}")
print(f"Most images from one lesion: {max(per_lesion.values())}")

# 4. Does any lesion have more than one diagnosis?
dx_per_lesion = defaultdict(set)
for r in rows:
    dx_per_lesion[r["lesion_id"]].add(r["dx"])
conflicts = [l for l, s in dx_per_lesion.items() if len(s) > 1]
print(f"Lesions with conflicting diagnoses: {len(conflicts)}")

# 5. Exact duplicate images
by_hash = defaultdict(list)
for image_id, path in paths.items():
    by_hash[hashlib.md5(path.read_bytes()).hexdigest()].append(image_id)
dupes = [g for g in by_hash.values() if len(g) > 1]
label_conflicts = [g for g in dupes if len({dx_of.get(i) for i in g}) > 1]
print(f"\nExact-duplicate groups: {len(dupes)} (with conflicting labels: {len(label_conflicts)})")