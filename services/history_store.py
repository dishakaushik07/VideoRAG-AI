"""Small in-memory per-session chat history store."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from flask import session


class SessionHistoryStore:
    """Store chat history for the current Flask browser session."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._history: dict[str, list[dict[str, Any]]] = {}

    def get(self) -> list[dict[str, Any]]:
        """Return the current session history list."""

        return self._history.setdefault(self._session_id(), [])

    def add(self, item: dict[str, Any]) -> None:
        """Append an item and enforce the configured history limit."""

        history = self.get()
        history.append(item)
        del history[:-self.limit]

    def clear(self) -> None:
        """Clear the current session history."""

        self._history[self._session_id()] = []

    @staticmethod
    def _session_id() -> str:
        session_id = session.get("session_id")
        if not session_id:
            session_id = uuid4().hex
            session["session_id"] = session_id
        return str(session_id)
