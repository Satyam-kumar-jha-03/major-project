"""
REALYTICS — Media Forensics & Audit History API (/api/analyze, /api/history, etc.)
"""
import hashlib
import logging
import os
import tempfile
import uuid
import cv2
from flask import Blueprint, g, jsonify, request
import magic
from werkzeug.utils import secure_filename

from auth import login_required, optional_auth
from config import (
    ALLOWED_IMAGE_EXTS,
    ALLOWED_IMAGE_MIMES,
    ALLOWED_VIDEO_EXTS,
    ALLOWED_VIDEO_MIMES,
    ENABLE_EXPLANATIONS,
    FREE_TRIAL_LIMIT,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    MAX_VIDEO_DURATION_SECONDS,
)
from models import MediaAnalysis, db
from predictor import predictor
from routes_auth import check_rate_limit

logger = logging.getLogger(__name__)
api_bp = Blueprint("api", __name__, url_prefix="/api")

# Track guest trials by IP hash in memory
_guest_trials: dict[str, int] = {}

GEMINI_CLIENT = None
if ENABLE_EXPLANATIONS and GEMINI_API_KEY:
    try:
        from google import genai
        GEMINI_CLIENT = genai.Client(api_key=GEMINI_API_KEY)
    except ImportError:
        logger.warning("google-genai not installed; explanations disabled.")


def _client_ip() -> str:
    return request.headers.get("X-Forwarded-For", request.remote_addr or "unknown").split(",")[0].strip()


def _detect_mime(raw_bytes: bytes) -> str:
    return magic.from_buffer(raw_bytes[:2048], mime=True)


def _generate_explanation(media_type: str, is_ai: bool, confidence: float, text_snippet: str = "") -> str:
    if not GEMINI_CLIENT:
        verdict = "synthetic generation markers" if is_ai else "authentic organic variance"
        return f"ConvNeXt forensic evaluation detected {verdict} with {confidence:.1f}% confidence."

    label = "AI-GENERATED" if is_ai else "HUMAN-CREATED"
    if media_type == "text":
        preview = text_snippet[:240].replace("\n", " ")
        prompt = (
            f"A detector classified this text as {label} ({confidence:.1f}% confidence). "
            f"Snippet: \"{preview}\". Write a concise 2-sentence forensic explanation."
        )
    else:
        prompt = (
            f"A ConvNeXt detector classified this {media_type} as {label} ({confidence:.1f}% confidence). "
            "Write a concise 2-sentence forensic explanation covering texture, lighting, or temporal artifacts."
        )
    try:
        response = GEMINI_CLIENT.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )
        return (response.text or "").strip()
    except Exception as exc:
        logger.error(f"Gemini explanation error: {exc}")
        return "Detailed explanation temporarily unavailable."


@api_bp.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "model": {"status": predictor.status_string()},
    })


@api_bp.route("/check_trial", methods=["GET"])
@optional_auth
def check_trial():
    if g.user_id:
        return jsonify({"free_remaining": 999})
    used = _guest_trials.get(_client_ip(), 0)
    return jsonify({"free_remaining": max(0, FREE_TRIAL_LIMIT - used)})


@api_bp.route("/analyze", methods=["POST"])
@optional_auth
def analyze():
    ip = _client_ip()
    rate_key = f"analyze:{g.user_id or ip}"
    if check_rate_limit(rate_key, limit=25, window=60):
        return jsonify({"success": False, "error": "Rate limit exceeded. Please wait a minute."}), 429

    # Enforce guest free-trial limit when unauthenticated
    if not g.user_id:
        used = _guest_trials.get(ip, 0)
        if used >= FREE_TRIAL_LIMIT:
            return jsonify({
                "success": False,
                "limit_reached": True,
                "error": "Free trial limit reached. Please sign in or create an account.",
            }), 403

    media_type = (request.form.get("type") or "").strip().lower()

    # ── TEXT ANALYSIS ───────────────────────────────────────────────────────
    if media_type == "text":
        text_content = (request.form.get("text") or "").strip()
        if not text_content:
            return jsonify({"success": False, "error": "No text provided."}), 400
        if len(text_content) > 15000:
            return jsonify({"success": False, "error": "Text exceeds 15,000 character limit."}), 400

        raw_bytes = text_content.encode("utf-8")
        file_hash = hashlib.sha256(raw_bytes).hexdigest()
        res = predictor.predict_text(text_content)
        explanation = _generate_explanation("text", res["isAI"], res["confidence"], text_content)
        filename = f"text_snippet_{uuid.uuid4().hex[:6]}.txt"
        file_size = len(raw_bytes)

    # ── IMAGE / VIDEO ANALYSIS ──────────────────────────────────────────────
    elif "file" in request.files:
        uploaded = request.files["file"]
        if not uploaded or not uploaded.filename:
            return jsonify({"success": False, "error": "No file uploaded."}), 400

        safe_name = secure_filename(uploaded.filename) or f"upload_{uuid.uuid4().hex[:8]}"
        ext = os.path.splitext(safe_name)[1].lower()
        if not media_type:
            media_type = "video" if ext in ALLOWED_VIDEO_EXTS else "image"

        raw_bytes = uploaded.read()
        file_size = len(raw_bytes)
        if file_size == 0:
            return jsonify({"success": False, "error": "Uploaded file is empty."}), 400

        mime = _detect_mime(raw_bytes)
        file_hash = hashlib.sha256(raw_bytes).hexdigest()

        # Fast SHA-256 cache lookup (avoids redundant inference on identical files)
        cached = (
            db.session.query(MediaAnalysis)
            .filter_by(file_hash=file_hash, media_type=media_type)
            .first()
        )

        if media_type == "image":
            if ext not in ALLOWED_IMAGE_EXTS or mime not in ALLOWED_IMAGE_MIMES:
                return jsonify({"success": False, "error": f"Unsupported image format ({mime})."}), 400

            if cached:
                res = {"isAI": cached.is_ai, "confidence": cached.confidence}
                explanation = cached.explanation
            else:
                res = predictor.predict_image_bytes(raw_bytes)
                explanation = None

        elif media_type == "video":
            if ext not in ALLOWED_VIDEO_EXTS or mime not in ALLOWED_VIDEO_MIMES:
                return jsonify({"success": False, "error": f"Unsupported video format ({mime})."}), 400

            if cached:
                res = {"isAI": cached.is_ai, "confidence": cached.confidence}
                explanation = cached.explanation
            else:
                tmp_path = None
                try:
                    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                        tmp.write(raw_bytes)
                        tmp_path = tmp.name

                    cap = cv2.VideoCapture(tmp_path)
                    try:
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                        duration = frames / fps if fps > 0 else 0
                    finally:
                        cap.release()

                    if duration > MAX_VIDEO_DURATION_SECONDS:
                        return jsonify({
                            "success": False,
                            "error": f"Video exceeds {MAX_VIDEO_DURATION_SECONDS}s maximum duration.",
                        }), 400

                    res = predictor.predict_video_file(tmp_path)
                    explanation = None
                finally:
                    if tmp_path and os.path.exists(tmp_path):
                        os.remove(tmp_path)
        else:
            return jsonify({"success": False, "error": "Invalid media type."}), 400

        filename = safe_name
    else:
        return jsonify({"success": False, "error": "Missing file or text payload."}), 400

    if not g.user_id:
        _guest_trials[ip] = _guest_trials.get(ip, 0) + 1

    record_id = str(uuid.uuid4())
    if g.user_id:
        record = MediaAnalysis(
            id=record_id,
            user_id=g.user_id,
            filename=filename,
            media_type=media_type,
            file_path=None,
            is_ai=res["isAI"],
            confidence=res["confidence"],
            explanation=explanation,
            file_hash=file_hash,
            file_size_bytes=file_size,
        )
        db.session.add(record)
        db.session.commit()

    remaining = 999 if g.user_id else max(0, FREE_TRIAL_LIMIT - _guest_trials.get(ip, 0))
    return jsonify({
        "success": True,
        "file_id": record_id,
        "isAI": res["isAI"],
        "confidence": res["confidence"],
        "file_hash": file_hash,
        "remaining_trials": remaining,
    })


@api_bp.route("/history", methods=["GET"])
@login_required
def history():
    rows = (
        db.session.query(MediaAnalysis)
        .filter_by(user_id=g.user_id)
        .order_by(MediaAnalysis.created_at.desc())
        .limit(200)
        .all()
    )
    return jsonify([r.to_dict() for r in rows])


@api_bp.route("/explain/<analysis_id>", methods=["GET"])
@login_required
def explain(analysis_id: str):
    record = db.session.get(MediaAnalysis, analysis_id)
    if not record:
        return jsonify({"success": False, "error": "Record not found."}), 404
    if record.user_id != g.user_id and g.user_role != "admin":
        return jsonify({"success": False, "error": "Access denied."}), 403

    if not record.explanation:
        record.explanation = _generate_explanation(record.media_type, record.is_ai, record.confidence)
        db.session.commit()

    return jsonify({"success": True, "explanation": record.explanation})


@api_bp.route("/delete/<analysis_id>", methods=["DELETE"])
@login_required
def delete_record(analysis_id: str):
    record = db.session.get(MediaAnalysis, analysis_id)
    if not record:
        return jsonify({"success": False, "error": "Record not found."}), 404
    if record.user_id != g.user_id and g.user_role != "admin":
        return jsonify({"success": False, "error": "Access denied."}), 403

    db.session.delete(record)
    db.session.commit()
    return jsonify({"success": True})
