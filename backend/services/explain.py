import base64
import io

import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import transforms

import model_registry
from services import explain, inference

NOTE = (
    "Warm colours mark the image regions that most influenced the model's "
    "decision. This is not a precise outline of any finding and may not match "
    "the region a clinician would examine."
)


def _reshape(tensor, height=14, width=14):
    """Drop the [CLS] token and lay the 196 patch tokens out as a 14x14 grid."""
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
    return result.permute(0, 3, 1, 2)


def heatmap_png_base64(module, image):
    """Grad-CAM overlay for the model's top predicted class, as a base64 PNG."""
    model, _, transform, device = inference._load(module)
    cfg = model_registry.MODULES[module]

    # The picture the model actually sees (same geometry as the preprocessing)
    if cfg["resize"] == "center_crop":
        view = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])
    else:
        view = transforms.Resize((224, 224))
    rgb = np.asarray(view(image.convert("RGB")), dtype=np.float32) / 255

    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        top_class = int(model(tensor).argmax(dim=1))  # the class the model predicts
    with GradCAM(model=model, target_layers=[model.blocks[-1].norm1],
                 reshape_transform=_reshape) as cam:
        heat = cam(input_tensor=tensor, targets=[ClassifierOutputTarget(top_class)])[0]
    overlay = show_cam_on_image(rgb, heat, use_rgb=True)
    buffer = io.BytesIO()
    Image.fromarray(overlay).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")