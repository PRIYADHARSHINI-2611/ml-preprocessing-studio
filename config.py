"""Application configuration for ML Preprocessing Studio."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


# Provides centralized configuration values for Flask, SQLAlchemy, uploads,
# security headers, and Gemini API settings from environment variables.
class Config:
    SECRET_KEY: str = os.environ.get(
        "FLASK_SECRET_KEY", "change-me-in-production-ml-studio-key"
    )
    GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL: str = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")
    GEMINI_EMBEDDING_MODEL: str = os.environ.get(
        "GEMINI_EMBEDDING_MODEL", "gemini-embedding-2"
    )

    UPLOAD_FOLDER: str = str(BASE_DIR / "uploads")
    OUTPUT_FOLDER: str = str(BASE_DIR / "outputs")
    KNOWLEDGE_BASE_FOLDER: str = str(BASE_DIR / "knowledge_base")
    INSTANCE_FOLDER: str = str(BASE_DIR / "instance")

    MAX_UPLOAD_MB: int = int(os.environ.get("MAX_UPLOAD_MB", "10"))
    MAX_CONTENT_LENGTH: int = MAX_UPLOAD_MB * 1024 * 1024
    ALLOWED_EXTENSIONS: set[str] = {".csv"}

    SQLALCHEMY_DATABASE_URI: str = os.environ.get(
        "DATABASE_URL", f"sqlite:///{BASE_DIR / 'instance' / 'studio.db'}"
    )
    SQLALCHEMY_TRACK_MODIFICATIONS: bool = False

    # Auto-cleanup threshold for temporary upload/output files (default 24 hours).
    UPLOAD_RETENTION_HOURS: int = int(os.environ.get("UPLOAD_RETENTION_HOURS", "24"))

    WTF_CSRF_ENABLED: bool = True
    SESSION_COOKIE_HTTPONLY: bool = True
    SESSION_COOKIE_SAMESITE: str = "Lax"


# Test-specific configuration disabling CSRF and isolating temporary paths.
class TestConfig(Config):
    TESTING: bool = True
    WTF_CSRF_ENABLED: bool = False
    SQLALCHEMY_DATABASE_URI: str = "sqlite:///:memory:"
