"""Per-user conversation state stored as JSON files."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from src.core.config import MEMORY_DIR
from src.core.contracts import UserContext, UserFact


def _model_dump(model: Any) -> dict[str, Any]:
    return model.model_dump() if hasattr(model, "model_dump") else model.dict()


class MemoryStore:
    def __init__(self, directory: Path = MEMORY_DIR):
        self.directory = Path(directory)

    def _path(self, session_id: str, user_id: str) -> Path:
        if not session_id or not user_id:
            raise ValueError("session_id and user_id are required")
        import hashlib
        key = hashlib.sha256(f"{user_id}\0{session_id}".encode()).hexdigest()
        return self.directory / f"{key}.json"

    def load(self, session_id: str, user_id: str) -> UserContext:
        path = self._path(session_id, user_id)
        if not path.exists():
            return UserContext(session_id=session_id, user_id=user_id)
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("session_id") != session_id or data.get("user_id") != user_id:
            raise ValueError("memory identity mismatch")
        return UserContext(**data)

    def save(self, context: UserContext) -> None:
        path = self._path(context.session_id, context.user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_name = None
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
                temp_name = stream.name
                json.dump(_model_dump(context), stream, ensure_ascii=False, indent=2)
            os.replace(temp_name, path)
        finally:
            if temp_name and os.path.exists(temp_name):
                os.unlink(temp_name)

    def add_message(self, session_id: str, user_id: str, role: str, content: str) -> UserContext:
        if role not in {"user", "assistant"}:
            raise ValueError("role must be user or assistant")
        context = self.load(session_id, user_id)
        context.history.append({"role": role, "content": content})
        self.save(context)
        return context

    def add_fact(self, session_id: str, user_id: str, fact: UserFact) -> UserContext:
        context = self.load(session_id, user_id)
        if not any(item.fact == fact.fact and item.source == fact.source for item in context.facts):
            context.facts.append(fact)
            self.save(context)
        return context

    def clear(self, session_id: str, user_id: str) -> None:
        self._path(session_id, user_id).unlink(missing_ok=True)
