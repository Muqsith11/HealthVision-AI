import io

from flask import Blueprint, jsonify, request
from PIL import Image, UnidentifiedImageError
from pymongo.errors import PyMongoError

from services import explain, history, inference

api = Blueprint("api", __name__, url_prefix="/api")

Image.MAX_IMAGE_PIXELS = 50_000_000  # refuse absurdly large images


def error(message, status):
    return jsonify({"error": message}), status


@api.get("/health")
def health():
    return jsonify({"status": "ok"})


@api.get("/modules")
def modules():
    return jsonify([
        {"id": name, "title": cfg["title"], "image_type": cfg["image_type"]}
        for name, cfg in inference.available_modules().items()
    ])


@api.post("/predict")
def predict():
    module = request.form.get("module", "")
    if module not in inference.available_modules():
        return error(f"Unknown or unavailable module '{module}'.", 400)

    file = request.files.get("image")
    if file is None or file.filename == "":
        return error("No image uploaded. Send the file in the 'image' field.", 400)

    try:
        data = file.read()
        Image.open(io.BytesIO(data)).verify()  # checks that the file really is an image
        image = Image.open(io.BytesIO(data))   # verify() uses up the file, so reopen it
        image.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        return error("The uploaded file is not a valid image.", 400)

    result = inference.predict(module, image)
    result["saved_to_history"] = history.save_analysis(result)
    if request.form.get("explain", "").lower() == "true":
        result["heatmap_png_base64"] = explain.heatmap_png_base64(module, image)
        result["heatmap_note"] = explain.NOTE
    return jsonify(result)


@api.get("/history")
def history_list():
    try:
        limit = min(max(int(request.args.get("limit", 20)), 1), 100)
    except ValueError:
        return error("limit must be a whole number.", 400)
    module = request.args.get("module") or None
    try:
        return jsonify(history.recent(limit, module))
    except PyMongoError:
        return error("The history database is not available.", 503)