from flask import Flask, jsonify
from flask_cors import CORS

from routes.api import api

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit
CORS(app, origins=["http://localhost:3000", "http://localhost:5173"])
app.register_blueprint(api)


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "File too large (max 10 MB)."}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False)