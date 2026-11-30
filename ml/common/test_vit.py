import urllib.request
from pathlib import Path

import timm
import torch
from PIL import Image
from timm.data import ImageNetInfo, create_transform, resolve_data_config

# 1. Pick the best device: Apple GPU (mps) if available, else CPU
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)

# 2. Download a sample photo next to this script
sample_path = Path(__file__).parent / "sample.png"
if not sample_path.exists():
    url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/beignets-task-guide.png"
    urllib.request.urlretrieve(url, sample_path)

# 3. Load the pretrained ViT-B/16 (downloads weights on first run)
model = timm.create_model("vit_base_patch16_224", pretrained=True)
model.eval().to(device)

# 4. Build the exact preprocessing this model expects (resize, crop, normalize)
config = resolve_data_config({}, model=model)
transform = create_transform(**config)

# 5. Run the prediction
image = Image.open(sample_path).convert("RGB")
batch = transform(image).unsqueeze(0).to(device)

with torch.no_grad():
    probs = model(batch).softmax(dim=1)[0]

# 6. Print the top 5 guesses
info = ImageNetInfo()
top_probs, top_ids = probs.topk(5)
for p, i in zip(top_probs, top_ids):
    print(f"{p.item() * 100:5.1f}%  {info.index_to_description(i.item())}")