import re
import secrets
from datetime import datetime, timezone
from pathlib import Path

from bson import ObjectId
from bson.errors import InvalidId
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from pymongo import ASCENDING, MongoClient
from pymongo.errors import DuplicateKeyError
from werkzeug.security import check_password_hash, generate_password_hash

from services.history import DB_NAME, MONGO_URI

ROLES = ("user", "professional", "admin")
TOKEN_MAX_AGE = 8 * 60 * 60  # tokens expire after 8 hours
KEY_FILE = Path(__file__).resolve().parent.parent / "secret.key"
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
# Used to spend the same time on unknown emails as on real ones
_DUMMY_HASH = generate_password_hash("not-a-real-password")

_client = None
_indexed = False


class AuthError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.message = message
        self.status = status


def _users():
    global _client, _indexed
    if _client is None:
        _client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
    users = _client[DB_NAME]["users"]
    if not _indexed:
        users.create_index([("email", ASCENDING)], unique=True)
        _indexed = True
    return users


def _secret():
    """Signing key, created on first use and kept in backend/secret.key (not in Git)."""
    if not KEY_FILE.exists():
        KEY_FILE.write_text(secrets.token_hex(32))
        KEY_FILE.chmod(0o600)
    return KEY_FILE.read_text().strip()


def _serializer():
    return URLSafeTimedSerializer(_secret(), salt="healthvision-auth")


def public(user):
    """The parts of a user record that are safe to send to the browser."""
    return {"id": str(user["_id"]), "name": user["name"],
            "email": user["email"], "role": user["role"]}


def create_user(name, email, password, role="user"):
    name = (name or "").strip()
    email = (email or "").strip().lower()
    if not name or len(name) > 80:
        raise AuthError("Please enter your name (up to 80 characters).")
    if len(email) > 254 or not EMAIL_PATTERN.match(email):
        raise AuthError("Please enter a valid email address.")
    if not isinstance(password, str) or not 8 <= len(password) <= 128:
        raise AuthError("The password must be 8 to 128 characters long.")
    if role not in ROLES:
        raise AuthError("Unknown role.")

    user = {
        "name": name,
        "email": email,
        "password_hash": generate_password_hash(password),
        "role": role,
        "created_at": datetime.now(timezone.utc),
    }
    try:
        user["_id"] = _users().insert_one(user).inserted_id
    except DuplicateKeyError:
        raise AuthError("An account with this email already exists.", 409)
    return public(user)


def authenticate(email, password):
    user = _users().find_one({"email": (email or "").strip().lower()})
    stored = user["password_hash"] if user else _DUMMY_HASH
    ok = check_password_hash(stored, password or "")
    if not user or not ok:
        raise AuthError("Incorrect email or password.", 401)
    return public(user)


def make_token(user):
    return _serializer().dumps({"uid": user["id"]})


def user_from_token(token, max_age=TOKEN_MAX_AGE):
    """Return the public user for a valid, unexpired token, otherwise None."""
    try:
        data = _serializer().loads(token, max_age=max_age)
        user = _users().find_one({"_id": ObjectId(data["uid"])})
    except (BadSignature, SignatureExpired, InvalidId, KeyError, TypeError):
        return None
    return public(user) if user else None


def list_users():
    return [public(u) for u in _users().find().sort("created_at", ASCENDING)]


def set_role(user_id, role):
    if role not in ROLES:
        raise AuthError("Unknown role.")
    try:
        result = _users().update_one({"_id": ObjectId(user_id)}, {"$set": {"role": role}})
    except InvalidId:
        raise AuthError("Unknown user.", 404)
    if result.matched_count == 0:
        raise AuthError("Unknown user.", 404)