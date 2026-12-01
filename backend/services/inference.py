import timm
import torch
from timm.data import resolve_data_config
from torchvision import transforms

import model_registry

_cache = {}  # module name -> (model, classes, transform, device)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def available_modules():
    """Modules that are enabled and whose weights file exists."""
    return {name: cfg for name, cfg in model_registry.MODULES.items()
            if cfg["enabled"] and cfg["checkpoint"].exists()}


def _load(module):
    """Load a model once, then reuse it for every request."""
    if module in _cache:
        return _cache[module]
    cfg = available_modules().get(module)
    if cfg is None:
        raise KeyError(f"Unknown or unavailable module: {module}")

    device = get_device()
    checkpoint = torch.load(cfg["checkpoint"], map_location="cpu")
    classes = checkpoint["classes"]
    model = timm.create_model("vit_base_patch16_224", pretrained=False,
                              num_classes=len(classes))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    data_config = resolve_data_config({}, model=model)
    if cfg["resize"] == "center_crop":
        steps = [transforms.Resize(256), transforms.CenterCrop(224)]
    else:
        steps = [transforms.Resize((224, 224))]
    transform = transforms.Compose(steps + [
        transforms.ToTensor(),
        transforms.Normalize(data_config["mean"], data_config["std"]),
    ])
    _cache[module] = (model, classes, transform, device)
    return _cache[module]


def predict(module, image):
    """Classify a PIL image with the given module's model."""
    model, classes, transform, device = _load(module)
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = model(tensor).softmax(dim=1)[0].cpu()
    top = int(probs.argmax())
    return {
        "module": module,
        "prediction": classes[top],
        "confidence": round(float(probs[top]), 4),
        "probabilities": {c: round(float(p), 4) for c, p in zip(classes, probs)},
        "disclaimer": model_registry.DISCLAIMER,
    }