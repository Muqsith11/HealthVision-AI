import hashlib
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path("datasets/brain_mri")

# Fingerprint every image: identical files get identical hashes
hashes = defaultdict(list)
for path in DATA_DIR.rglob("*.jpg"):
    hashes[hashlib.md5(path.read_bytes()).hexdigest()].append(path)

total = sum(len(v) for v in hashes.values())
dupe_groups = [v for v in hashes.values() if len(v) > 1]

# A group is "cross-split" if it has files in both Training and Testing
cross_split = [g for g in dupe_groups
               if {p.parts[2] for p in g} == {"Training", "Testing"}]

print(f"Total images:            {total}")
print(f"Unique images:           {len(hashes)}")
print(f"Duplicate groups:        {len(dupe_groups)}")
print(f"Groups across train/test: {len(cross_split)}")

for group in cross_split[:5]:
    print("  e.g.", [str(p.relative_to(DATA_DIR)) for p in group])