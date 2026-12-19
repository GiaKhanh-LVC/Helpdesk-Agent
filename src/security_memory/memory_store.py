"""Per-user conversation state stored as JSON files.

`history` is scoped per `(user_id, session_id)`.
`facts` are persisted per `user_id` so returning customers keep facts across sessions (#3).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from src.core.config import MEMORY_DIR
from src.core.contracts import UserContext, UserFact


def _model_dump(model: Any) -> dict[str, Any]:
    return model.model_dump() if hasattr(model, "model_dump") else model.dict()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temp_name = stream.name
            json.dump(payload, stream, ensure_ascii=False, indent=2)
        os.replace(temp_name, path)
    finally:
        if temp_name and os.path.exists(temp_name):
            os.unlink(temp_name)


def _merge_facts(primary: list[UserFact], secondary: list[UserFact]) -> list[UserFact]:
    merged: list[UserFact] = []
    seen: set[tuple[str, str]] = set()
    for item in (*primary, *secondary):
        sig = (item.fact, item.source)
        if sig not in seen:
            seen.add(sig)
            merged.append(item)
    return merged


class MemoryStore:
    def __init__(self, directory: Path = MEMORY_DIR):
        self.directory = Path(directory)

    def _path(self, session_id: str, user_id: str) -> Path:
        if not session_id or not user_id:
            raise ValueError("session_id and user_id are required")
        key = hashlib.sha256(f"{user_id}\0{session_id}".encode()).hexdigest()
        return self.directory / f"{key}.json"

    def _facts_path(self, user_id: str) -> Path:
        if not user_id:
            raise ValueError("user_id is required")
        key = hashlib.sha256(f"facts\0{user_id}".encode()).hexdigest()
        return self.directory / f"facts_{key}.json"

    def _load_user_facts(self, user_id: str) -> list[UserFact]:
        path = self._facts_path(user_id)
        if not path.exists():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("user_id") != user_id:
            raise ValueError("facts identity mismatch")
        return [UserFact(**item) for item in data.get("facts", [])]

    def _save_user_facts(self, user_id: str, facts: list[UserFact]) -> None:
        payload = {"user_id": user_id, "facts": [_model_dump(item) for item in facts]}
        _atomic_write_json(self._facts_path(user_id), payload)

    def load(self, session_id: str, user_id: str) -> UserContext:
        path = self._path(session_id, user_id)
        user_facts = self._load_user_facts(user_id)
        if not path.exists():
            return UserContext(session_id=session_id, user_id=user_id, facts=user_facts)
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("session_id") != session_id or data.get("user_id") != user_id:
            raise ValueError("memory identity mismatch")
        session_ctx = UserContext(**data)
        session_ctx.facts = _merge_facts(user_facts, session_ctx.facts)
        return session_ctx

    def save(self, context: UserContext) -> None:
        path = self._path(context.session_id, context.user_id)
        _atomic_write_json(path, _model_dump(context))

    def add_message(self, session_id: str, user_id: str, role: str, content: str) -> UserContext:
        if role not in {"user", "assistant"}:
            raise ValueError("role must be user or assistant")
        context = self.load(session_id, user_id)
        context.history.append({"role": role, "content": content})
        self.save(context)
        return context

    def add_fact(self, session_id: str, user_id: str, fact: UserFact) -> UserContext:
        context = self.load(session_id, user_id)
        updated_facts = _merge_facts(context.facts, [fact])
        if len(updated_facts) != len(context.facts):
            context.facts = updated_facts
            self._save_user_facts(user_id, updated_facts)
            self.save(context)
        else:
            existing_user_facts = self._load_user_facts(user_id)
            merged_user_facts = _merge_facts(existing_user_facts, [fact])
            if len(merged_user_facts) != len(existing_user_facts):
                self._save_user_facts(user_id, merged_user_facts)
        return context

    def clear(self, session_id: str, user_id: str, *, clear_facts: bool = False) -> None:
        self._path(session_id, user_id).unlink(missing_ok=True)
        if clear_facts:
            self._facts_path(user_id).unlink(missing_ok=True)
