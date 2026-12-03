from functools import wraps

from flask import g, jsonify, request
from pymongo.errors import PyMongoError

from services import auth


def require_login(*roles):
    """Allow the request only for a signed-in user (optionally only for certain roles)."""
    def decorator(view):
        @wraps(view)
        def wrapper(*args, **kwargs):
            header = request.headers.get("Authorization", "")
            token = header[7:] if header.startswith("Bearer ") else ""
            try:
                user = auth.user_from_token(token) if token else None
            except PyMongoError:
                return jsonify({"error": "The account database is not available."}), 503
            if user is None:
                return jsonify({"error": "Please sign in."}), 401
            if roles and user["role"] not in roles:
                return jsonify({"error": "You do not have permission to do this."}), 403
            g.user = user
            return view(*args, **kwargs)
        return wrapper
    return decorator