"""Discover indexed and uploaded videos for the web library."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from flask import url_for


@dataclass(frozen=True)
class VideoItem:
    """Video metadata displayed in the library."""

    title: str
    number: str
    filename: str
    duration: str
    duration_seconds: float | None
    indexed: bool
    playable: bool
    media_url: str | None
    watch_url: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class VideoLibrary:
    """Build library cards from transcript JSON files and local media files."""

    def __init__(
        self,
        json_dir: Path,
        video_dirs: list[Path],
    ) -> None:
        self.json_dir = json_dir
        self.video_dirs = video_dirs

    def list_videos(self) -> list[VideoItem]:
        """Return indexed videos, enriched with playable files when present."""

        media_files = self._discover_media_files()
        items: list[VideoItem] = []

        for json_path in sorted(self.json_dir.glob("*.json")):
            metadata = self._read_json_metadata(json_path)
            title = metadata["title"]
            number = metadata["number"]
            media_path = self._match_media_file(media_files, title, number)
            filename = media_path.name if media_path else json_path.name
            duration_seconds = (
                self._probe_duration(media_path)
                if media_path
                else metadata["duration_seconds"]
            )
            items.append(
                VideoItem(
                    title=title,
                    number=number,
                    filename=filename,
                    duration=self._format_duration(duration_seconds),
                    duration_seconds=duration_seconds,
                    indexed=True,
                    playable=media_path is not None,
                    media_url=self.media_url(media_path.name) if media_path else None,
                    watch_url=self.watch_url(media_path.name) if media_path else None,
                )
            )

        indexed_keys = {(item.title.lower(), item.number) for item in items}
        for media_path in media_files:
            title = self._title_from_filename(media_path.name)
            number = self._number_from_filename(media_path.name)
            if (title.lower(), number) in indexed_keys:
                continue
            duration_seconds = self._probe_duration(media_path)
            items.append(
                VideoItem(
                    title=title,
                    number=number,
                    filename=media_path.name,
                    duration=self._format_duration(duration_seconds),
                    duration_seconds=duration_seconds,
                    indexed=False,
                    playable=True,
                    media_url=self.media_url(media_path.name),
                    watch_url=self.watch_url(media_path.name),
                )
            )

        return sorted(items, key=lambda item: self._sort_key(item.number, item.title))

    def find_media_path(self, filename: str) -> Path | None:
        """Find a media file by filename in allowed video directories."""

        safe_name = Path(filename).name
        for video_dir in self.video_dirs:
            candidate = video_dir / safe_name
            if candidate.exists() and candidate.is_file():
                return candidate
        return None

    def enrich_source(self, source: dict[str, Any] | None) -> dict[str, Any] | None:
        """Attach watch/media URLs to a RAG source chunk when video is found."""

        if not source:
            return source

        title = str(source.get("video_name", ""))
        number = str(source.get("video_number", ""))
        media_path = self._match_media_file(self._discover_media_files(), title, number)
        if not media_path:
            return source

        start = float(source.get("start", 0) or 0)
        enriched = dict(source)
        enriched["media_url"] = self.media_url(media_path.name)
        enriched["watch_url"] = self.watch_url(media_path.name, start=start)
        return enriched

    @staticmethod
    def media_url(filename: str) -> str:
        return url_for("main.video_media", filename=filename)

    @staticmethod
    def watch_url(filename: str, start: float | None = None) -> str:
        values: dict[str, Any] = {"filename": filename}
        if start is not None:
            values["t"] = int(start)
        return url_for("main.video_watch", **values)

    def _discover_media_files(self) -> list[Path]:
        extensions = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
        files: list[Path] = []
        seen: set[str] = set()
        for video_dir in self.video_dirs:
            if not video_dir.exists():
                continue
            for path in video_dir.iterdir():
                if not path.is_file() or path.suffix.lower() not in extensions:
                    continue
                if path.name.lower() in seen:
                    continue
                files.append(path)
                seen.add(path.name.lower())
        return files

    def _read_json_metadata(self, json_path: Path) -> dict[str, Any]:
        with json_path.open("r", encoding="utf-8") as file:
            content = json.load(file)

        chunks = content.get("chunks", [])
        first_chunk = chunks[0] if chunks else {}
        title = str(first_chunk.get("title") or self._title_from_filename(json_path.name))
        number = str(first_chunk.get("number") or self._number_from_filename(json_path.name))
        duration_seconds = max(
            (float(chunk.get("end", 0) or 0) for chunk in chunks),
            default=None,
        )
        return {
            "title": title,
            "number": number,
            "duration_seconds": duration_seconds,
        }

    def _match_media_file(
        self,
        media_files: list[Path],
        title: str,
        number: str,
    ) -> Path | None:
        normalized_title = self._normalize(title)
        padded_number = str(number).zfill(2)
        raw_number = str(number)

        for path in media_files:
            normalized_name = self._normalize(path.stem)
            if normalized_title and normalized_title in normalized_name:
                return path
            if re.search(rf"(#|tutorial\s*)0?{re.escape(raw_number)}\b", path.name, re.I):
                return path
            if normalized_name.startswith(f"{padded_number}_") or normalized_name.startswith(
                f"{raw_number}_"
            ):
                return path
        return None

    @staticmethod
    def _probe_duration(path: Path | None) -> float | None:
        if not path:
            return None
        try:
            completed = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(path),
                ],
                capture_output=True,
                check=True,
                text=True,
                timeout=20,
            )
            return float(completed.stdout.strip())
        except (OSError, subprocess.SubprocessError, ValueError):
            return None

    @staticmethod
    def _format_duration(seconds: float | None) -> str:
        if seconds is None:
            return "Duration unavailable"
        total_seconds = max(0, int(seconds))
        hours, remainder = divmod(total_seconds, 3600)
        minutes, secs = divmod(remainder, 60)
        if hours:
            return f"{hours}:{minutes:02d}:{secs:02d}"
        return f"{minutes}:{secs:02d}"

    @staticmethod
    def _title_from_filename(filename: str) -> str:
        stem = Path(filename).stem
        stem = re.sub(r"\.mp3$", "", stem, flags=re.I)
        stem = re.sub(r"^\d+[_\-\s]+", "", stem)
        stem = re.split(r"\s+[|｜]\s+| \[", stem)[0]
        return stem.replace("_", " ").strip() or filename

    @staticmethod
    def _number_from_filename(filename: str) -> str:
        match = re.search(r"(?:#|^)(\d+)", filename)
        return match.group(1) if match else ""

    @staticmethod
    def _normalize(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()

    @staticmethod
    def _sort_key(number: str, title: str) -> tuple[int, str]:
        try:
            return int(number), title.lower()
        except ValueError:
            return 9999, title.lower()
