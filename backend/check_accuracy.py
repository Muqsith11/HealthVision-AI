import sys
from pathlib import Path

from PIL import Image

from services.inference import predict

module, test_dir = sys.argv[1], Path(sys.argv[2])

correct = total = 0
for class_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
    for path in sorted(class_dir.glob("*.jp*g")):
        result = predict(module, Image.open(path))
        correct += result["prediction"] == class_dir.name  # folder name = true class
        total += 1
print(f"{module}: {correct}/{total} correct = {correct / total:.4f}")