import json
import sys

from PIL import Image

from services.inference import predict

module, image_path = sys.argv[1], sys.argv[2]
print(json.dumps(predict(module, Image.open(image_path)), indent=2))