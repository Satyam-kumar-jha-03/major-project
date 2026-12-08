"""
REALYTICS — Zero-Dependency Frontend Preview & Mock API Server
Uses Python standard library only (no Flask or external packages needed).
Run: python backend/preview_server.py
"""
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import random
from urllib.parse import unquote, urlparse
import uuid

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend" if (PROJECT_ROOT / "frontend").is_dir() else BACKEND_DIR

SESSION_STATE = {
    "user_email": None,
    "trial_used": False,
}

MOCK_RECORDS = [
    {
        "id": "a1b2c3d4-0001-4000-8000-000000000001",
        "filename": "press_release_photo.jpg",
        "media_type": "image",
        "is_ai": True,
        "confidence": 94.6,
        "explanation": "Detected uniform frequency artifacts in background textures and asymmetric specular highlights consistent with diffusion synthesis.",
        "created_at": datetime.now(timezone.utc).isoformat(),
    },
    {
        "id": "a1b2c3d4-0002-4000-8000-000000000002",
        "filename": "interview_statement.txt",
        "media_type": "text",
        "is_ai": False,
        "confidence": 88.2,
        "explanation": "High sentence-length variance and natural idiomatic phrasing indicate human authorship.",
        "created_at": datetime.now(timezone.utc).isoformat(),
    },
]

PAGE_ROUTES = {
    "/": "homes.html",
    "/app": "home.html",
    "/dashboard": "dashboard.html",
    "/login": "login.html",
    "/register": "register.html",
}


class PreviewHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def _serve_file(self, filename):
        target = (FRONTEND_DIR / filename).resolve()
        if not str(target).startswith(str(FRONTEND_DIR.resolve())) or not target.is_file():
            self.send_error(404, "File not found")
            return

        content = target.read_bytes()
        mime, _ = mimetypes.guess_type(str(target))
        self.send_response(200)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(content)

    def _read_json(self):
        length = int(self.headers.get("Content-Length", 0))
        if length <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            return {}

    def do_GET(self):
        path = unquote(urlparse(self.path).path)

        if path == "/api/health":
            return self._send_json({"status": "healthy", "model": {"status": "demo_mode"}})

        if path == "/api/me":
            email = SESSION_STATE["user_email"]
            if not email:
                return self._send_json({"success": False, "error": "Not authenticated"}, 401)
            return self._send_json({"success": True, "user": {"id": "preview-user-01", "email": email, "role": "analyst"}})

        if path == "/api/check_trial":
            return self._send_json({"free_remaining": 0 if SESSION_STATE["trial_used"] else 1})

        if path == "/api/history":
            return self._send_json(MOCK_RECORDS)

        if path.startswith("/api/explain/"):
            rec_id = path.split("/api/explain/", 1)[1]
            for rec in MOCK_RECORDS:
                if rec["id"] == rec_id:
                    return self._send_json({"success": True, "explanation": rec["explanation"]})
            return self._send_json({"success": False, "error": "Record not found"}, 404)

        if path in PAGE_ROUTES:
            return self._serve_file(PAGE_ROUTES[path])

        return self._serve_file(path.lstrip("/"))

    def do_POST(self):
        path = unquote(urlparse(self.path).path)

        if path in ("/api/login", "/api/register"):
            data = self._read_json()
            email = (data.get("email") or "analyst@realytics.io").strip().lower()
            SESSION_STATE["user_email"] = email
            status = 201 if path == "/api/register" else 200
            return self._send_json({"success": True, "user": {"id": "preview-user-01", "email": email}}, status)

        if path == "/api/logout":
            SESSION_STATE["user_email"] = None
            return self._send_json({"success": True})

        if path == "/api/analyze":
            # Consume remaining request body
            length = int(self.headers.get("Content-Length", 0))
            if length > 0:
                self.rfile.read(length)

            if not SESSION_STATE["user_email"]:
                if SESSION_STATE["trial_used"]:
                    return self._send_json({"success": False, "limit_reached": True, "error": "Free trial limit reached."}, 403)
                SESSION_STATE["trial_used"] = True

            is_ai = random.choice([True, False])
            confidence = round(random.uniform(74.0, 97.5), 1)
            rec_id = str(uuid.uuid4())

            MOCK_RECORDS.insert(0, {
                "id": rec_id,
                "filename": f"uploaded_sample_{rec_id[:6]}",
                "media_type": "image",
                "is_ai": is_ai,
                "confidence": confidence,
                "explanation": f"Mock preview evaluation ({'synthetic artifacts detected' if is_ai else 'natural variance verified'}).",
                "created_at": datetime.now(timezone.utc).isoformat(),
            })

            return self._send_json({
                "success": True,
                "file_id": rec_id,
                "isAI": is_ai,
                "confidence": confidence,
                "remaining_trials": 0,
            })

        self.send_error(404, "Endpoint not found")

    def do_DELETE(self):
        global MOCK_RECORDS
        path = unquote(urlparse(self.path).path)
        if path.startswith("/api/delete/"):
            rec_id = path.split("/api/delete/", 1)[1]
            MOCK_RECORDS = [r for r in MOCK_RECORDS if r["id"] != rec_id]
            return self._send_json({"success": True})
        self.send_error(404, "Endpoint not found")


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 5000), PreviewHandler)
    print(f"Serving REALYTICS frontend from: {FRONTEND_DIR}")
    print("Open http://127.0.0.1:5000 in your browser (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()