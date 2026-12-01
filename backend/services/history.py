import logging
from datetime import datetime, timezone

from pymongo import DESCENDING, MongoClient
from pymongo.errors import PyMongoError

MONGO_URI = "mongodb://127.0.0.1:27017"
DB_NAME = "healthvision"

log = logging.getLogger(__name__)
_client = None


def _collection():
    global _client
    if _client is None:
        _client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
    return _client[DB_NAME]["analyses"]


def save_analysis(result):
    """Store the outcome of one analysis. The image itself is never stored.
    Returns True if saved, False if the database was unavailable."""
    doc = {
        "module": result["module"],
        "prediction": result["prediction"],
        "confidence": result["confidence"],
        "probabilities": result["probabilities"],
        "created_at": datetime.now(timezone.utc),
    }
    try:
        _collection().insert_one(doc)
        return True
    except PyMongoError:
        log.exception("Could not save analysis to MongoDB")
        return False


def recent(limit=20, module=None):
    """Latest analyses, newest first. Raises PyMongoError if the database is down."""
    query = {"module": module} if module else {}
    docs = _collection().find(query).sort("created_at", DESCENDING).limit(limit)
    return [{
        "id": str(d["_id"]),
        "module": d["module"],
        "prediction": d["prediction"],
        "confidence": d["confidence"],
        "probabilities": d["probabilities"],
        "created_at": d["created_at"].replace(tzinfo=timezone.utc).isoformat(),
    } for d in docs]