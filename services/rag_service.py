"""Reusable RAG pipeline wrapper for the existing indexed videos."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import requests
from requests import RequestException
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class RagServiceError(RuntimeError):
    """Raised when the local RAG pipeline cannot complete a request."""


@dataclass(frozen=True)
class SourceChunk:
    """A retrieved transcript chunk from the indexed video corpus."""

    video_name: str
    video_number: str
    start: float
    end: float
    timestamp: str
    transcript_snippet: str
    score: float
    watch_url: str | None = None
    media_url: str | None = None


@dataclass(frozen=True)
class RagAnswer:
    """Structured response returned to Flask routes and the chat UI."""

    question: str
    answer: str
    source: SourceChunk | None
    sources: list[SourceChunk]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the answer."""

        return {
            "question": self.question,
            "answer": self.answer,
            "source": asdict(self.source) if self.source else None,
            "sources": [asdict(source) for source in self.sources],
        }


class RagService:
    """Query the existing embeddings and local Ollama models."""

    def __init__(
        self,
        embeddings_path: Path,
        ollama_base_url: str,
        embedding_model: str,
        generation_model: str,
        timeout: float,
        top_results: int,
        project_root: Path,
    ) -> None:
        self.embeddings_path = embeddings_path
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.embedding_model = embedding_model
        self.generation_model = generation_model
        self.timeout = timeout
        self.top_results = top_results
        self.project_root = project_root
        self._df: pd.DataFrame | None = None
        self._embedding_matrix: np.ndarray | None = None

    def answer_question(self, question: str) -> RagAnswer:
        """Answer a user question from the indexed video transcripts."""

        cleaned_question = question.strip()
        if not cleaned_question:
            raise RagServiceError("Question cannot be empty.")

        df = self._load_embeddings()
        question_embedding = self._create_embedding([cleaned_question])[0]
        retrieved_df, scores = self._retrieve_chunks(df, question_embedding)
        prompt = self._build_prompt(cleaned_question, retrieved_df)
        self._write_text_file("prompt.txt", prompt)

        answer = self._generate_answer(prompt)
        self._write_text_file("response.txt", answer)

        sources = self._build_sources(retrieved_df, scores)
        return RagAnswer(
            question=cleaned_question,
            answer=answer,
            source=sources[0] if sources else None,
            sources=sources,
        )

    def _load_embeddings(self) -> pd.DataFrame:
        if self._df is not None:
            return self._df

        if not self.embeddings_path.exists():
            raise RagServiceError(
                f"Embeddings file not found: {self.embeddings_path}"
            )

        logger.info("Loading embeddings from %s", self.embeddings_path)
        df = joblib.load(self.embeddings_path)
        required_columns = {"title", "number", "start", "end", "text", "embedding"}
        missing_columns = required_columns.difference(df.columns)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise RagServiceError(f"Embeddings are missing columns: {missing}")

        self._df = df
        self._embedding_matrix = np.vstack(df["embedding"].values)
        return df

    def reload_index(self) -> None:
        """Reload embeddings on the next request after the index changes."""

        self._df = None
        self._embedding_matrix = None

    def _create_embedding(self, text_list: list[str]) -> list[list[float]]:
        try:
            response = requests.post(
                f"{self.ollama_base_url}/api/embed",
                json={
                    "model": self.embedding_model,
                    "input": text_list,
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
        except RequestException as exc:
            logger.exception("Failed to create embeddings with Ollama.")
            raise RagServiceError(
                "Could not create query embedding. Is Ollama running?"
            ) from exc

        data = response.json()
        embeddings = data.get("embeddings")
        if not embeddings:
            raise RagServiceError("Ollama did not return embeddings.")
        return embeddings

    def _retrieve_chunks(
        self,
        df: pd.DataFrame,
        question_embedding: list[float],
    ) -> tuple[pd.DataFrame, np.ndarray]:
        if self._embedding_matrix is None:
            self._embedding_matrix = np.vstack(df["embedding"].values)

        question_vector = np.array(question_embedding)
        expected_dimension = self._embedding_matrix.shape[1]
        if question_vector.shape[0] != expected_dimension:
            raise RagServiceError(
                "Query embedding dimension does not match the saved video index. "
                f"Expected {expected_dimension}, got {question_vector.shape[0]}."
            )

        similarities = cosine_similarity(
            self._embedding_matrix,
            [question_vector],
        ).flatten()
        top_indexes = similarities.argsort()[::-1][: self.top_results]
        return df.iloc[top_indexes], similarities[top_indexes]

    def _build_prompt(self, question: str, retrieved_df: pd.DataFrame) -> str:
        records_json = retrieved_df[
            ["title", "number", "start", "end", "text"]
        ].to_json(orient="records")

        return f'''I am teaching web development in my Sigma web development course. Here are video subtitle chunks containing video title, video number, start time in seconds, end time in seconds, the text at that time:

{records_json}
---------------------------------
"{question}"
User asked this question related to the video chunks, you have to answer in a human way (dont mention the above format, its just for you) where and how much content is taught in which video (in which video and at what timestamp) and guide the user to go to that particular video. If user asks unrelated question, tell him that you can only answer questions related to the course
'''

    def _generate_answer(self, prompt: str) -> str:
        try:
            response = requests.post(
                f"{self.ollama_base_url}/api/generate",
                json={
                    "model": self.generation_model,
                    "prompt": prompt,
                    "stream": False,
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
        except RequestException as exc:
            logger.exception("Failed to generate answer with Ollama.")
            raise RagServiceError(
                "Could not generate an answer from the local LLM."
            ) from exc

        data = response.json()
        answer = data.get("response", "").strip()
        if not answer:
            raise RagServiceError("Ollama returned an empty answer.")
        logger.info("Generated RAG answer with model %s", self.generation_model)
        return answer

    def _build_sources(
        self,
        retrieved_df: pd.DataFrame,
        scores: np.ndarray,
    ) -> list[SourceChunk]:
        sources: list[SourceChunk] = []
        for (_, row), score in zip(retrieved_df.iterrows(), scores):
            start = float(row["start"])
            end = float(row["end"])
            sources.append(
                SourceChunk(
                    video_name=str(row["title"]),
                    video_number=str(row["number"]),
                    start=start,
                    end=end,
                    timestamp=self._format_timestamp(start),
                    transcript_snippet=str(row["text"]).strip(),
                    score=round(float(score), 4),
                )
            )
        return sources

    def _write_text_file(self, filename: str, content: str) -> None:
        path = self.project_root / filename
        try:
            path.write_text(content, encoding="utf-8")
        except OSError:
            logger.exception("Could not write %s", path)

    @staticmethod
    def _format_timestamp(seconds: float) -> str:
        total_seconds = max(0, int(seconds))
        hours, remainder = divmod(total_seconds, 3600)
        minutes, secs = divmod(remainder, 60)
        if hours:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"
