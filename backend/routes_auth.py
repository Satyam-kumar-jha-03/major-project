"""
REALYTICS — JWT Auth Blueprint (/api/register, /api/login, /api/me, /api/logout)
"""
import re
import threading
import time
import uuid
from flask import Blueprint, g, jsonify, request

from auth import (
    generate_token,
    hash_password,
    login_required,
    validate_password_strength,
    verify_password,
)
from config import ENABLE_DEMO_LOGIN
from models import User, db, utc_now

auth_bp = Blueprint("auth", __name__, url_prefix="/api")

_rate_lock = threading.Lock()
_rate_buckets: dict[str, list[float]] = {}


def check_rate_limit(key: str, limit: int = 10, window: int = 60) -> bool:
    now = time.time()
    with _rate_lock:
        hits = [t for t in _rate_buckets.get(key, []) if now - t < window]
        if len(hits) >= limit:
            _rate_buckets[key] = hits
            return True
        hits.append(now)
        _rate_buckets[key] = hits
        return False


@auth_bp.route("/register", methods=["POST"])
def register():
    ip = request.headers.get("X-Forwarded-For", request.remote_addr or "unknown").split(",")[0].strip()
    if check_rate_limit(f"reg:{ip}", limit=6, window=60):
        return jsonify({"success": False, "error": "Too many attempts. Try again shortly."}), 429

    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""

    if not email or not re.match(r"^[\w\.-]+@[\w\.-]+\.\w+$", email):
        return jsonify({"success": False, "error": "A valid email address is required."}), 400

    valid_pw, msg = validate_password_strength(password)
    if not valid_pw:
        return jsonify({"success": False, "error": msg}), 400

    if db.session.query(User).filter_by(email=email).first():
        return jsonify({"success": False, "error": "An account with this email already exists."}), 409

    user = User(
        id=str(uuid.uuid4()),
        email=email,
        password_hash=hash_password(password),
        role="analyst",
        created_at=utc_now(),
        last_login=utc_now(),
    )
    db.session.add(user)
    db.session.commit()

    token = generate_token(user.id, user.email, user.role)
    return jsonify({"success": True, "token": token, "user": user.to_dict()}), 201


@auth_bp.route("/login", methods=["POST"])
def login():
    ip = request.headers.get("X-Forwarded-For", request.remote_addr or "unknown").split(",")[0].strip()
    if check_rate_limit(f"login:{ip}", limit=10, window=60):
        return jsonify({"success": False, "error": "Too many login attempts. Wait 60 seconds."}), 429

    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""

    if not email or not password:
        return jsonify({"success": False, "error": "Email and password are required."}), 400

    user = db.session.query(User).filter_by(email=email).first()
    if not user or not verify_password(password, user.password_hash):
        return jsonify({"success": False, "error": "Invalid email or password."}), 401

    user.last_login = utc_now()
    db.session.commit()

    token = generate_token(user.id, user.email, user.role)
    return jsonify({"success": True, "token": token, "user": user.to_dict()})


@auth_bp.route("/demo-login", methods=["POST"])
def demo_login():
    if not ENABLE_DEMO_LOGIN:
        return jsonify({"success": False, "error": "Demo login is disabled in this environment."}), 403

    demo_email = "analyst@realytics.io"
    user = db.session.query(User).filter_by(email=demo_email).first()
    if not user:
        user = User(
            id="demo-analyst-uuid-001",
            email=demo_email,
            password_hash=hash_password(str(uuid.uuid4())),
            role="analyst",
            created_at=utc_now(),
            last_login=utc_now(),
        )
        db.session.add(user)
        db.session.commit()

    token = generate_token(user.id, user.email, user.role)
    return jsonify({"success": True, "token": token, "user": user.to_dict()})


@auth_bp.route("/me", methods=["GET"])
@login_required
def me():
    user = db.session.get(User, g.user_id)
    if not user:
        return jsonify({"success": False, "error": "User not found."}), 404
    return jsonify({"success": True, "user": user.to_dict()})


@auth_bp.route("/logout", methods=["POST"])
def logout():
    # Stateless JWT logout: client discards token from sessionStorage/localStorage
    return jsonify({"success": True, "message": "Signed out."})