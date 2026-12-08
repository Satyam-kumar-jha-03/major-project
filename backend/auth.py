"""
REALYTICS — Pure JWT Authentication & Password Security
Strictly uses Authorization: Bearer <token> headers (no query-string tokens).
"""
from datetime import datetime, timedelta, timezone
from functools import wraps
import re
from flask import g, jsonify, request
import jwt
from werkzeug.security import check_password_hash, generate_password_hash

from config import JWT_EXPIRATION_HOURS, JWT_SECRET_KEY


def hash_password(password: str) -> str:
    return generate_password_hash(password, method="scrypt")


def verify_password(password: str, hashed: str) -> bool:
    if not hashed or not password:
        return False
    try:
        return check_password_hash(hashed, password)
    except Exception:
        return False


def validate_password_strength(password: str) -> tuple[bool, str]:
    if not password or len(password) < 8:
        return False, "Password must be at least 8 characters long."
    if not re.search(r"[A-Z]", password):
        return False, "Password must contain at least one uppercase letter."
    if not re.search(r"[0-9]", password):
        return False, "Password must contain at least one digit."
    return True, "OK"


def generate_token(user_id: str, email: str, role: str = "analyst") -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user_id),
        "email": email,
        "role": role,
        "iat": now,
        "exp": now + timedelta(hours=JWT_EXPIRATION_HOURS),
    }
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm="HS256")


def decode_token(token: str) -> dict | None:
    try:
        return jwt.decode(token, JWT_SECRET_KEY, algorithms=["HS256"])
    except jwt.PyJWTError:
        return None


def _extract_bearer_payload() -> dict | None:
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        return jsonify({"success": True, "token": token, "user": user.to_dict()})
    token = auth_header.split(" ", 1)[1].strip()
    return decode_token(token) if token else None


def login_required(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        payload = _extract_bearer_payload()
        if not payload or not payload.get("sub"):
            return jsonify({"success": False, "error": "Authentication required."}), 401

        g.user_id = str(payload["sub"])
        g.user_email = payload.get("email", "")
        g.user_role = payload.get("role", "analyst")
        return f(*args, **kwargs)

    return wrapper


def optional_auth(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        payload = _extract_bearer_payload()
        if payload and payload.get("sub"):
            g.user_id = str(payload["sub"])
            g.user_email = payload.get("email", "")
            g.user_role = payload.get("role", "analyst")
        else:
            g.user_id = None
            g.user_email = None
            g.user_role = "guest"
        return f(*args, **kwargs)

    return wrapper
