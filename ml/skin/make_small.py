import shutil
from pathlib import Path

from PIL import Image

SRC = Path("datasets/skin")
DST = Path("datasets/skin_small")
FOLDERS = ["HAM10000_images_part_1", "HAM10000_images_part_2"]
SHORT_SIDE = 256

(DST / "images").mkdir(parents=True, exist_ok=True)

count = 0
for folder in FOLDERS:
    for path in sorted((SRC / folder).glob("*.jpg")):
        image = Image.open(path).convert("RGB")
        w, h = image.size
        scale = SHORT_SIDE / min(w, h)
        image = image.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)
        image.save(DST / "images" / path.name, quality=92)
        count += 1

shutil.copy(SRC / "HAM10000_metadata.csv", DST / "HAM10000_metadata.csv")
print(f"Resized {count} images into {DST}")