"""
REALYTICS — Centralized Configuration (Render + SQLite + JWT + ConvNeXtSmall)
"""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        env_path = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(dotenv_path=env_path)
except ImportError:
    pass


def get_bool(name: str, default: bool = False) -> bool:
    val = os.environ.get(name)
    return default if val is None else val.strip().lower() in {"1", "true", "yes", "on"}


def get_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (ValueError, TypeError):
        return default


BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
MODELS_DIR = Path(os.environ.get("MODELS_DIR", PROJECT_ROOT / "models"))
UPLOAD_FOLDER = Path(os.environ.get("UPLOAD_FOLDER", BACKEND_DIR / "uploads"))

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

ENV = os.environ.get("FLASK_ENV", "production").lower()
DEMO_MODE = get_bool("DEMO_MODE", default=False)
ENABLE_DEMO_LOGIN = get_bool("ENABLE_DEMO_LOGIN", default=False)

# CORS: Set ALLOWED_ORIGINS on Render to your Vercel URL, e.g. "https://realytics.vercel.app"
raw_origins = os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:5000")
ALLOWED_ORIGINS = [o.strip() for o in raw_origins.split(",") if o.strip()]

# SQLite (Mount a Render Persistent Disk at /var/data and set SQLITE_PATH=/var/data/analysis.db)
DEFAULT_DB = BACKEND_DIR / "analysis.db"
SQLITE_PATH = Path(os.environ.get("SQLITE_PATH", DEFAULT_DB))
SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
DATABASE_URI = f"sqlite:///{SQLITE_PATH.as_posix()}"

# JWT Security
JWT_SECRET_KEY = os.environ.get("JWT_SECRET_KEY", "")
if not JWT_SECRET_KEY:
    if ENV == "production":
        raise RuntimeError("CRITICAL: JWT_SECRET_KEY environment variable must be set in production.")
    JWT_SECRET_KEY = "local-dev-only-secret-change-me"

JWT_EXPIRATION_HOURS = get_int("JWT_EXPIRATION_HOURS", 24)
FREE_TRIAL_LIMIT = get_int("FREE_TRIAL_LIMIT", 1)

# File Limits & Allowed Types
MAX_CONTENT_LENGTH = get_int("MAX_CONTENT_LENGTH", 50 * 1024 * 1024)  # 50 MB
ALLOWED_IMAGE_MIMES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_VIDEO_MIMES = {"video/mp4", "video/quicktime", "video/x-msvideo", "video/webm"}
ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".webm"}

# Canonical Model (ConvNeXtSmall 256x256)
CANONICAL_BACKBONE = "ConvNeXtSmall"
DEFAULT_IMG_SIZE = get_int("IMG_SIZE", 256)
VIDEO_BATCH_SIZE = get_int("VIDEO_BATCH_SIZE", 16)
MAX_VIDEO_DURATION_SECONDS = get_int("MAX_VIDEO_DURATION_SECONDS", 180)
FRAME_SAMPLE_INTERVAL = get_int("FRAME_SAMPLE_INTERVAL", 15)
MAX_FRAMES_TO_ANALYZE = get_int("MAX_FRAMES_TO_ANALYZE", 96)

# Gemini Explanations
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-1.5-flash")
ENABLE_EXPLANATIONS = get_bool("ENABLE_EXPLANATIONS", default=bool(GEMINI_API_KEY))