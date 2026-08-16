"""
database.py — MongoDB connection and schema helpers for EFIS.

Collections:
  users        — Auth credentials + profile
  transactions — Per-user transaction history
  assets       — Per-user asset inventory
  chats        — Per-user chat messages (RAG advisor history)
"""

from __future__ import annotations
import os
from datetime import datetime, timezone
from pymongo import MongoClient, ASCENDING, DESCENDING
from bson import ObjectId
from dotenv import load_dotenv

load_dotenv()

IS_PROD = os.getenv("FLASK_ENV") == "production"

MONGO_URI = os.getenv("MONGO_URI")
if not MONGO_URI:
    if IS_PROD:
        raise RuntimeError("MONGO_URI environment variable is required in production environment.")
    MONGO_URI = "mongodb://localhost:27017/"

DB_NAME = os.getenv("DB_NAME", "efis")

_client = None


def get_db():
    global _client
    if _client is None:
        _client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    return _client[DB_NAME]


def get_collection(name: str):
    return get_db()[name]


def ensure_indexes():
    """Call once at app startup to create necessary indexes."""
    db = get_db()
    db.users.create_index("username", unique=True)
    db.users.create_index("email",    unique=True)
    db.transactions.create_index([("user_id", ASCENDING), ("date", DESCENDING)])
    db.assets.create_index("user_id")
    db.chats.create_index([("user_id", ASCENDING), ("timestamp", DESCENDING)])
    print("[DB] Indexes ensured.")


# ── Document constructors ─────────────────────────────────────────────────────

def make_user(username: str, email: str, password_hash: str) -> dict:
    return {
        "username":      username.strip().lower(),
        "email":         email.strip().lower(),
        "password_hash": password_hash,
        "created_at":    datetime.now(timezone.utc),
        # Per-user overridable weights (editable in Settings page)
        # Starting with an empty dict, weights will be added dynamically.
        "liquidity_weights": {},
        "rigidity_rules": {
            "rent": "essential", "food": "essential",
            "fuel": "essential",  "utilities": "essential",
            "groceries": "essential", "medical": "essential",
            "books": "flexible",  "entertainment": "flexible",
            "dining": "flexible", "shopping": "flexible",
        },
    }


def make_transaction(user_id, date: str, amount: float,
                     category: str, txn_type: str, description: str = "") -> dict:
    return {
        "user_id":     ObjectId(user_id) if isinstance(user_id, str) else user_id,
        "date":        date,
        "amount":      abs(float(amount)),
        "category":    category.strip().lower(),
        "type":        txn_type.strip().lower(),
        "description": description,
        "created_at":  datetime.now(timezone.utc),
    }


def make_asset(user_id, asset_type: str, value: float, label: str = "", weight: float = None) -> dict:
    return {
        "user_id":    ObjectId(user_id) if isinstance(user_id, str) else user_id,
        "asset_type": asset_type.strip().lower(),
        "value":      float(value),
        "label":      label,
        "weight":     weight, # Optional weight provided during upload
        "created_at": datetime.now(timezone.utc),
    }


def make_chat(user_id, role: str, content: str,
              query_type: str = "qualitative", metrics_snapshot: dict = None) -> dict:
    return {
        "user_id":          ObjectId(user_id) if isinstance(user_id, str) else user_id,
        "role":             role,
        "content":          content,
        "query_type":       query_type,
        "metrics_snapshot": metrics_snapshot or {},
        "timestamp":        datetime.now(timezone.utc),
    }
