"""Application configuration for VideoRAG AI."""

from __future__ import annotations

import os
from pathlib import Path


class Config:
    """Central Flask and RAG configuration."""

    PROJECT_ROOT = Path(__file__).resolve().parent
    EMBEDDINGS_PATH = PROJECT_ROOT / os.getenv(
        "RAG_EMBEDDINGS_PATH",
        "embeddings.joblib",
    )
    JSON_DIR = PROJECT_ROOT / os.getenv("RAG_JSON_DIR", "jsons")
    VIDEO_DIR = PROJECT_ROOT / os.getenv("RAG_VIDEO_DIR", "videos")
    AUDIO_DIR = PROJECT_ROOT / os.getenv("RAG_AUDIO_DIR", "audios")
    DATA_DIR = PROJECT_ROOT / os.getenv("RAG_DATA_DIR", "data")

    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "bge-m3")
    GENERATION_MODEL = os.getenv("OLLAMA_GENERATION_MODEL", "llama3.2")
    OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "120"))
    WHISPER_MODEL = os.getenv("WHISPER_MODEL", "large-v2")

    TOP_RESULTS = int(os.getenv("RAG_TOP_RESULTS", "5"))
    HISTORY_LIMIT = int(os.getenv("CHAT_HISTORY_LIMIT", "12"))
    MAX_CONTENT_LENGTH = int(os.getenv("MAX_UPLOAD_MB", "1024")) * 1024 * 1024
    ALLOWED_VIDEO_EXTENSIONS = {"mp4", "mov", "mkv", "webm", "avi", "m4v"}

    SECRET_KEY = os.getenv("SECRET_KEY", "videorag-ai-dev-secret")
    FLASK_HOST = os.getenv("FLASK_HOST", "127.0.0.1")
    FLASK_PORT = int(os.getenv("FLASK_PORT", "5000"))
    DEBUG = os.getenv("FLASK_DEBUG", "0") == "1"
