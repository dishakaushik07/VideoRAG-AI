"""HTTP routes for the VideoRAG AI web interface."""

from __future__ import annotations

import logging

from flask import (
    Blueprint,
    abort,
    current_app,
    jsonify,
    render_template,
    request,
    send_file,
)

from services.history_store import SessionHistoryStore
from services.rag_service import RagService, RagServiceError
from services.upload_pipeline import UploadPipeline
from services.video_library import VideoLibrary

logger = logging.getLogger(__name__)
main_bp = Blueprint("main", __name__)


@main_bp.get("/")
def landing() -> str:
    """Render the portfolio landing page."""

    return render_template("landing.html")


@main_bp.get("/chat")
def chat() -> str:
    """Render the chat interface."""

    return render_template("chat.html")


@main_bp.get("/videos")
def videos() -> str:
    """Render the indexed video library."""

    video_library: VideoLibrary = current_app.extensions["video_library"]
    return render_template("videos.html", videos=video_library.list_videos())


@main_bp.get("/videos/watch/<path:filename>")
def video_watch(filename: str) -> str:
    """Render a playable video page."""

    video_library: VideoLibrary = current_app.extensions["video_library"]
    media_path = video_library.find_media_path(filename)
    if not media_path:
        abort(404)

    start = request.args.get("t", "0")
    return render_template(
        "video_watch.html",
        filename=media_path.name,
        title=media_path.stem,
        media_url=video_library.media_url(media_path.name),
        start=max(0, int(float(start or 0))),
    )


@main_bp.get("/media/videos/<path:filename>")
def video_media(filename: str):
    """Stream a known local video file to the browser."""

    video_library: VideoLibrary = current_app.extensions["video_library"]
    media_path = video_library.find_media_path(filename)
    if not media_path:
        abort(404)
    return send_file(media_path, conditional=True)


@main_bp.get("/admin")
def admin() -> str:
    """Render the upload admin panel."""

    return render_template("admin.html")


@main_bp.post("/admin/upload")
def admin_upload():
    """Upload a video and run the indexing pipeline."""

    upload = request.files.get("video")
    if upload is None:
        return jsonify({"ok": False, "message": "Please choose a video file."}), 400

    pipeline: UploadPipeline = current_app.extensions["upload_pipeline"]
    result = pipeline.process_upload(upload)
    status_code = 200 if result.ok else 400
    return jsonify(
        {
            "ok": result.ok,
            "message": result.message,
            "steps": result.steps,
            "video": result.video,
        }
    ), status_code


@main_bp.post("/ask")
def ask():
    """Answer a question using the real indexed-video RAG pipeline."""

    payload = request.get_json(silent=True) or request.form
    question = str(payload.get("question", "")).strip()
    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    rag_service: RagService = current_app.extensions["rag_service"]
    try:
        result = rag_service.answer_question(question).to_dict()
    except RagServiceError as exc:
        logger.warning("RAG request failed: %s", exc)
        return jsonify({"error": str(exc)}), 503
    except Exception as exc:  # pragma: no cover - defensive logging for web use
        logger.exception("Unexpected RAG request failure.")
        return jsonify({"error": "Something went wrong while answering."}), 500

    video_library: VideoLibrary = current_app.extensions["video_library"]
    result["source"] = video_library.enrich_source(result["source"])
    result["sources"] = [
        video_library.enrich_source(source) or source for source in result["sources"]
    ]

    history_item = {
        "question": question,
        "answer": result["answer"],
        "source": result["source"],
    }
    history_store: SessionHistoryStore = current_app.extensions["history_store"]
    history_store.add(history_item)

    return jsonify(result)


@main_bp.get("/history")
def history() -> str:
    """Render or return the current browser session chat history."""

    history_store: SessionHistoryStore = current_app.extensions["history_store"]
    if request.args.get("format") == "json":
        return jsonify({"history": history_store.get()})

    return render_template("history.html", history=history_store.get())


@main_bp.delete("/history")
def clear_history():
    """Clear the current session chat history."""

    history_store: SessionHistoryStore = current_app.extensions["history_store"]
    history_store.clear()
    return jsonify({"ok": True, "history": []})
