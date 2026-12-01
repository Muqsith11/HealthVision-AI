import base64
import sys

from PIL import Image

from services import explain

module, image_path, out_path = sys.argv[1:4]
png = explain.heatmap_png_base64(module, Image.open(image_path))
with open(out_path, "wb") as f:
    f.write(base64.b64decode(png))
print("saved", out_path)