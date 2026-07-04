"""Flask entrypoint for VideoRAG AI."""

from __future__ import annotations

import logging

from flask import Flask

from config import Config
from routes import main_bp
from services.history_store import SessionHistoryStore
from services.rag_service import RagService
from services.upload_pipeline import UploadPipeline
from services.video_library import VideoLibrary


def create_app(config_class: type[Config] = Config) -> Flask:
    """Create and configure the Flask application."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    app = Flask(__name__)
    app.config.from_object(config_class)
    for directory in (
        app.config["VIDEO_DIR"],
        app.config["AUDIO_DIR"],
        app.config["JSON_DIR"],
        app.config["DATA_DIR"],
    ):
        directory.mkdir(parents=True, exist_ok=True)

    app.extensions["rag_service"] = RagService(
        embeddings_path=app.config["EMBEDDINGS_PATH"],
        ollama_base_url=app.config["OLLAMA_BASE_URL"],
        embedding_model=app.config["EMBEDDING_MODEL"],
        generation_model=app.config["GENERATION_MODEL"],
        timeout=app.config["OLLAMA_TIMEOUT"],
        top_results=app.config["TOP_RESULTS"],
        project_root=app.config["PROJECT_ROOT"],
    )
    video_dirs = [
        app.config["VIDEO_DIR"],
        app.config["PROJECT_ROOT"].parent / "videos",
    ]
    app.extensions["video_library"] = VideoLibrary(
        json_dir=app.config["JSON_DIR"],
        video_dirs=video_dirs,
    )
    app.extensions["history_store"] = SessionHistoryStore(
        limit=app.config["HISTORY_LIMIT"],
    )
    app.extensions["upload_pipeline"] = UploadPipeline(
        project_root=app.config["PROJECT_ROOT"],
        video_dir=app.config["VIDEO_DIR"],
        audio_dir=app.config["AUDIO_DIR"],
        json_dir=app.config["JSON_DIR"],
        embeddings_path=app.config["EMBEDDINGS_PATH"],
        allowed_extensions=app.config["ALLOWED_VIDEO_EXTENSIONS"],
        whisper_model=app.config["WHISPER_MODEL"],
        ollama_base_url=app.config["OLLAMA_BASE_URL"],
        embedding_model=app.config["EMBEDDING_MODEL"],
        timeout=app.config["OLLAMA_TIMEOUT"],
        rag_service=app.extensions["rag_service"],
    )
    app.register_blueprint(main_bp)

    return app


app = create_app()


if __name__ == "__main__":
    app.run(
        host=app.config["FLASK_HOST"],
        port=app.config["FLASK_PORT"],
        debug=app.config["DEBUG"],
    )
