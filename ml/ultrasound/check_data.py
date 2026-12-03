import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

DATA_DIR = Path("datasets/ultrasound/curated_busi")


def label_of(path):
    return path.name.split("_")[0]  # benign_id_100.png -> benign


images = sorted((DATA_DIR / "images").glob("*.png"))
masks = {p.name for p in (DATA_DIR / "masks").glob("*.png")}

# 1. Image <-> mask matching
expected = {f"{p.stem}_mask.png" for p in images}
print(f"Images: {len(images)} | masks: {len(masks)}")
print(f"Images without a mask: {len(expected - masks)} | masks without an image: {len(masks - expected)}")

# 2. Classes, sizes, colour modes
print("\nImages per class:", dict(Counter(label_of(p) for p in images)))
sizes, modes = Counter(), Counter()
for p in images:
    with Image.open(p) as im:
        sizes[im.size] += 1
        modes[im.mode] += 1
print("Colour modes:", dict(modes))
print("Most common sizes:", sizes.most_common(4), f"({len(sizes)} different sizes in total)")

# 3. Exact duplicates
by_hash = defaultdict(list)
for p in images:
    by_hash[hashlib.md5(p.read_bytes()).hexdigest()].append(p)
dupes = [g for g in by_hash.values() if len(g) > 1]
conflicts = [g for g in dupes if len({label_of(p) for p in g}) > 1]
print(f"\nExact-duplicate groups: {len(dupes)} (with conflicting labels: {len(conflicts)})")


# 4. Near-duplicates: 8x8 grayscale fingerprint, flag pairs differing in <= 3 bits
def fingerprint(path):
    with Image.open(path) as im:
        small = im.convert("L").resize((8, 8), Image.Resampling.LANCZOS)
    pixels = list(small.getdata())
    mean = sum(pixels) / len(pixels)
    return sum(1 << i for i, v in enumerate(pixels) if v > mean)


prints = [(p, fingerprint(p)) for p in images]
near = []
for i in range(len(prints)):
    for j in range(i + 1, len(prints)):
        distance = bin(prints[i][1] ^ prints[j][1]).count("1")
        if distance <= 3:
            near.append((prints[i][0], prints[j][0], distance))

cross_class = [pair for pair in near if label_of(pair[0]) != label_of(pair[1])]
print(f"Near-duplicate candidate pairs: {len(near)} (across different classes: {len(cross_class)})")
for a, b, d in near[:6]:
    print(f"  e.g. {a.name} <-> {b.name} (distance {d})")