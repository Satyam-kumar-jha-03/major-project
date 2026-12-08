"""
REALYTICS — Decoupled Flask API Server (Render Deployment)
"""
import logging
from flask import Flask, jsonify
from flask_cors import CORS

from config import ALLOWED_ORIGINS, DATABASE_URI, MAX_CONTENT_LENGTH
from models import db
from routes_api import api_bp
from routes_auth import auth_bp

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

app = Flask(__name__)
app.config["SQLALCHEMY_DATABASE_URI"] = DATABASE_URI
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# Strict CORS for Vercel frontend
CORS(
    app,
    resources={r"/api/*": {"origins": ALLOWED_ORIGINS}},
    allow_headers=["Content-Type", "Authorization"],
    methods=["GET", "POST", "DELETE", "OPTIONS"],
)

db.init_app(app)
app.register_blueprint(auth_bp)
app.register_blueprint(api_bp)


@app.after_request
def security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


@app.errorhandler(413)
def payload_too_large(_err):
    return jsonify({"success": False, "error": "File exceeds 50MB limit."}), 413


with app.app_context():
    db.create_all()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)