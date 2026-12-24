"""Local filesystem storage and room-state persistence for the API layer."""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from app.schemas import RoomDetail

ROOM_STATE_FILENAME = "room.json"


class RoomNotFoundError(Exception):
    """Raised when a requested room does not exist in local storage."""


def validate_room_id(room_id: str) -> str:
    """Validate a room identifier before using it as a path segment."""

    if not isinstance(room_id, str) or not room_id.strip():
        raise ValueError("room_id must be a non-empty string")
    if (
        "/" in room_id
        or "\\" in room_id
        or "\x00" in room_id
        or room_id in {".", ".."}
        or ".." in room_id
    ):
        raise ValueError("room_id must not contain path separators or traversal segments")
    return room_id


class RoomStore:
    """Persists RoomDetail state and resolves room-scoped artifacts safely."""

    def __init__(self, storage_dir: str | Path) -> None:
        self.storage_dir = Path(storage_dir).expanduser().resolve()
        self.rooms_dir = self.storage_dir / "rooms"
        self._locks_guard = threading.Lock()
        self._room_locks: dict[str, threading.RLock] = {}

    def _room_lock(self, room_id: str) -> threading.RLock:
        validate_room_id(room_id)
        with self._locks_guard:
            lock = self._room_locks.get(room_id)
            if lock is None:
                lock = threading.RLock()
                self._room_locks[room_id] = lock
            return lock

    @contextmanager
    def room_lock(self, room_id: str) -> Iterator[None]:
        """Serialize state mutations for a single room within this process."""

        lock = self._room_lock(room_id)
        with lock:
            yield

    def room_dir(self, room_id: str) -> Path:
        validate_room_id(room_id)
        return self.rooms_dir / room_id

    def state_path(self, room_id: str) -> Path:
        return self.room_dir(room_id) / ROOM_STATE_FILENAME

    def create_room_dir(self, room_id: str) -> Path:
        room_dir = self.room_dir(room_id)
        room_dir.mkdir(parents=True, exist_ok=False)
        return room_dir

    def load_room(self, room_id: str) -> RoomDetail:
        path = self.state_path(room_id)
        if not path.is_file():
            raise RoomNotFoundError(room_id)
        try:
            return RoomDetail.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Room state file is unreadable for {room_id}: {exc}") from exc

    def save_room(self, room: RoomDetail) -> None:
        room_dir = self.room_dir(room.room_id)
        room_dir.mkdir(parents=True, exist_ok=True)
        target = room_dir / ROOM_STATE_FILENAME
        payload = room.model_dump_json(indent=2)
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=room_dir,
                prefix=".room-",
                suffix=".json.tmp",
                delete=False,
            ) as handle:
                temp_path = Path(handle.name)
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, target)
            temp_path = None
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    def remove_scene_dir(self, room_id: str) -> None:
        scene_dir = self.room_dir(room_id) / "scene"
        if scene_dir.exists():
            shutil.rmtree(scene_dir, ignore_errors=True)

    def remove_room_dir(self, room_id: str) -> None:
        room_dir = self.room_dir(room_id)
        if room_dir.exists():
            shutil.rmtree(room_dir, ignore_errors=True)

    def resolve_asset_path(
        self,
        room_id: str,
        relative_path: str,
        *,
        allowed_roots: tuple[str, ...] = ("frames", "vision", "scene"),
    ) -> Path | None:
        """Resolve a room-scoped asset path, rejecting traversal and metadata files."""

        if not isinstance(relative_path, str) or not relative_path or "\x00" in relative_path:
            return None
        rel = Path(relative_path)
        if rel.is_absolute():
            return None
        parts = rel.parts
        if not parts or parts[0] not in allowed_roots:
            return None
        if any(part in {"", ".", ".."} for part in parts):
            return None
        try:
            root = self.room_dir(room_id).resolve()
            candidate = (root / rel).resolve()
            candidate.relative_to(root)
        except (OSError, ValueError):
            return None
        if not candidate.is_file():
            return None
        return candidate
