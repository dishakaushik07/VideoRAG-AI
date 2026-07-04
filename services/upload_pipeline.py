"""Admin upload pipeline for adding new videos to the RAG index."""

from __future__ import annotations

import importlib
import json
import logging
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import requests
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from services.rag_service import RagService

logger = logging.getLogger(__name__)


class UploadPipelineError(RuntimeError):
    """Raised when a video cannot be indexed."""


@dataclass
class PipelineResult:
    """Structured upload status for the admin page."""

    ok: bool
    message: str
    steps: list[str] = field(default_factory=list)
    video: dict[str, Any] | None = None


class UploadPipeline:
    """Run the existing video to transcript to embeddings workflow."""

    def __init__(
        self,
        project_root: Path,
        video_dir: Path,
        audio_dir: Path,
        json_dir: Path,
        embeddings_path: Path,
        allowed_extensions: set[str],
        whisper_model: str,
        ollama_base_url: str,
        embedding_model: str,
        timeout: float,
        rag_service: RagService,
    ) -> None:
        self.project_root = project_root
        self.video_dir = video_dir
        self.audio_dir = audio_dir
        self.json_dir = json_dir
        self.embeddings_path = embeddings_path
        self.allowed_extensions = allowed_extensions
        self.whisper_model = whisper_model
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.embedding_model = embedding_model
        self.timeout = timeout
        self.rag_service = rag_service

    def process_upload(self, upload: FileStorage) -> PipelineResult:
        """Save and index an uploaded video file."""

        steps: list[str] = []
        try:
            filename = self._save_video(upload)
            video_path = self.video_dir / filename
            steps.append(f"Uploaded {filename}")

            audio_path = self._convert_video_to_audio(video_path)
            steps.append("Converted video to MP3 audio")

            transcript_path, chunks = self._transcribe_audio(audio_path)
            steps.append("Created timestamped transcript JSON")

            added_count = self._append_embeddings(chunks)
            steps.append(f"Updated embeddings with {added_count} transcript chunks")

            self.rag_service.reload_index()
            steps.append("Reloaded the RAG index")

            return PipelineResult(
                ok=True,
                message="Video uploaded and indexed successfully.",
                steps=steps,
                video={
                    "filename": filename,
                    "transcript": transcript_path.name,
                    "chunks": added_count,
                },
            )
        except UploadPipelineError as exc:
            logger.warning("Upload pipeline failed: %s", exc)
            return PipelineResult(ok=False, message=str(exc), steps=steps)
        except Exception as exc:  # pragma: no cover - admin safety net
            logger.exception("Unexpected upload pipeline failure.")
            return PipelineResult(
                ok=False,
                message="Upload failed while updating the RAG index.",
                steps=steps,
            )

    def _save_video(self, upload: FileStorage) -> str:
        filename = secure_filename(upload.filename or "")
        if not filename:
            raise UploadPipelineError("Please choose a video file.")

        extension = filename.rsplit(".", 1)[-1].lower()
        if extension not in self.allowed_extensions:
            allowed = ", ".join(sorted(self.allowed_extensions))
            raise UploadPipelineError(f"Unsupported video type. Allowed: {allowed}.")

        self.video_dir.mkdir(parents=True, exist_ok=True)
        destination = self.video_dir / filename
        upload.save(destination)
        return filename

    def _convert_video_to_audio(self, video_path: Path) -> Path:
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        audio_path = self.audio_dir / f"{video_path.stem}.mp3"
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(video_path),
                    str(audio_path),
                ],
                capture_output=True,
                check=True,
                text=True,
                timeout=900,
            )
        except FileNotFoundError as exc:
            raise UploadPipelineError("ffmpeg is required but was not found.") from exc
        except subprocess.CalledProcessError as exc:
            logger.error("ffmpeg failed: %s", exc.stderr)
            raise UploadPipelineError("Could not convert the video to audio.") from exc
        return audio_path

    def _transcribe_audio(self, audio_path: Path) -> tuple[Path, list[dict[str, Any]]]:
        whisper = self._import_whisper()
        try:
            model = whisper.load_model(self.whisper_model)
            result = model.transcribe(
                audio=str(audio_path),
                language="hi",
                task="translate",
                word_timestamps=False,
            )
        except Exception as exc:
            logger.exception("Whisper transcription failed.")
            raise UploadPipelineError(
                "Could not transcribe the audio with Whisper."
            ) from exc

        number = self._next_video_number()
        title = audio_path.stem
        chunks = [
            {
                "number": number,
                "title": title,
                "start": segment["start"],
                "end": segment["end"],
                "text": segment["text"],
            }
            for segment in result.get("segments", [])
        ]
        if not chunks:
            raise UploadPipelineError("Whisper did not return transcript chunks.")

        self.json_dir.mkdir(parents=True, exist_ok=True)
        transcript_path = self.json_dir / f"{audio_path.name}.json"
        with transcript_path.open("w", encoding="utf-8") as file:
            json.dump({"chunks": chunks, "text": result.get("text", "")}, file)
        return transcript_path, chunks

    def _append_embeddings(self, chunks: list[dict[str, Any]]) -> int:
        texts = [chunk["text"] for chunk in chunks]
        embeddings = self._create_embeddings(texts)

        if len(embeddings) != len(chunks):
            raise UploadPipelineError("Embedding count did not match transcript chunks.")

        existing_df = joblib.load(self.embeddings_path)
        next_chunk_id = int(existing_df["chunk_id"].max()) + 1 if len(existing_df) else 0

        records = []
        for chunk, embedding in zip(chunks, embeddings):
            record = dict(chunk)
            record["chunk_id"] = next_chunk_id
            record["embedding"] = embedding
            records.append(record)
            next_chunk_id += 1

        updated_df = pd.concat(
            [existing_df, pd.DataFrame.from_records(records)],
            ignore_index=True,
        )
        joblib.dump(updated_df, self.embeddings_path)
        return len(records)

    def _create_embeddings(self, texts: list[str]) -> list[list[float]]:
        try:
            response = requests.post(
                f"{self.ollama_base_url}/api/embed",
                json={
                    "model": self.embedding_model,
                    "input": texts,
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise UploadPipelineError("Could not create embeddings with Ollama.") from exc

        embeddings = response.json().get("embeddings")
        if not embeddings:
            raise UploadPipelineError("Ollama did not return embeddings.")
        return embeddings

    def _import_whisper(self):
        try:
            return importlib.import_module("whisper")
        except ImportError:
            local_whisper = self.project_root.parent / "whisper"
            if local_whisper.exists():
                sys.path.insert(0, str(local_whisper))
                try:
                    return importlib.import_module("whisper")
                except ImportError:
                    pass
            raise UploadPipelineError(
                "Whisper is not installed. Install openai-whisper and torch to enable uploads."
            )

    def _next_video_number(self) -> str:
        numbers: list[int] = []
        for json_path in self.json_dir.glob("*.json"):
            try:
                with json_path.open("r", encoding="utf-8") as file:
                    chunks = json.load(file).get("chunks", [])
                if chunks:
                    numbers.append(int(chunks[0].get("number", 0)))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                continue
        return str(max(numbers, default=0) + 1)
