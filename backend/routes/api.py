import io

from flask import Blueprint, g, jsonify, request
from PIL import Image, UnidentifiedImageError
from pymongo.errors import PyMongoError

from routes.guards import require_login
from services import auth, explain, history, inference

api = Blueprint("api", __name__, url_prefix="/api")

Image.MAX_IMAGE_PIXELS = 50_000_000  # refuse absurdly large images


def error(message, status):
    return jsonify({"error": message}), status


def json_body():
    return request.get_json(silent=True) or {}


@api.get("/health")
def health():
    return jsonify({"status": "ok"})


# ---- accounts -------------------------------------------------------------

@api.post("/register")
def register():
    body = json_body()
    try:
        user = auth.create_user(body.get("name"), body.get("email"), body.get("password"))
    except auth.AuthError as exc:
        return error(exc.message, exc.status)
    except PyMongoError:
        return error("The account database is not available.", 503)
    return jsonify({"user": user, "token": auth.make_token(user)}), 201


@api.post("/login")
def login():
    body = json_body()
    try:
        user = auth.authenticate(body.get("email"), body.get("password"))
    except auth.AuthError as exc:
        return error(exc.message, exc.status)
    except PyMongoError:
        return error("The account database is not available.", 503)
    return jsonify({"user": user, "token": auth.make_token(user)})


@api.get("/me")
@require_login()
def me():
    return jsonify(g.user)


# ---- analysis -------------------------------------------------------------

@api.get("/modules")
def modules():
    return jsonify([
        {"id": name, "title": cfg["title"], "image_type": cfg["image_type"]}
        for name, cfg in inference.available_modules().items()
    ])


@api.post("/predict")
@require_login()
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
    result["saved_to_history"] = history.save_analysis(result, g.user)
    if request.form.get("explain", "").lower() == "true":
        result["heatmap_png_base64"] = explain.heatmap_png_base64(module, image)
        result["heatmap_note"] = explain.NOTE
    return jsonify(result)


@api.get("/history")
@require_login()
def history_list():
    try:
        limit = min(max(int(request.args.get("limit", 20)), 1), 100)
    except ValueError:
        return error("limit must be a whole number.", 400)
    module = request.args.get("module") or None
    # Users see their own analyses; professionals and admins see everyone's results.
    own_only = g.user["role"] == "user"
    try:
        return jsonify(history.recent(limit, module, g.user["id"] if own_only else None))
    except PyMongoError:
        return error("The history database is not available.", 503)


# ---- administration -------------------------------------------------------

@api.get("/admin/users")
@require_login("admin")
def admin_users():
    try:
        return jsonify(auth.list_users())
    except PyMongoError:
        return error("The account database is not available.", 503)


@api.patch("/admin/users/<user_id>/role")
@require_login("admin")
def admin_set_role(user_id):
    role = json_body().get("role")
    try:
        users = auth.list_users()
        target = next((u for u in users if u["id"] == user_id), None)
        admins = [u for u in users if u["role"] == "admin"]
        if target and target["role"] == "admin" and role != "admin" and len(admins) == 1:
            return error("You cannot remove the last administrator.", 400)
        auth.set_role(user_id, role)
    except auth.AuthError as exc:
        return error(exc.message, exc.status)
    except PyMongoError:
        return error("The account database is not available.", 503)
    return jsonify({"id": user_id, "role": role})