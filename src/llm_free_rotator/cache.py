"""Pluggable cache backends. Default: a JSON file under the user cache dir."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional


class _CacheProtocol:
    def get(self, key: str) -> Optional[Any]: ...
    def set(self, key: str, value: Any) -> None: ...


class MemoryCache:
    """In-process dict. State lost on exit. Useful for tests and short scripts."""

    def __init__(self) -> None:
        self._d: Dict[str, Any] = {}

    def get(self, key: str) -> Optional[Any]:
        return self._d.get(key)

    def set(self, key: str, value: Any) -> None:
        self._d[key] = value


def _default_cache_path() -> Path:
    env = os.getenv("LLM_FREE_ROTATOR_CACHE")
    if env:
        return Path(env)
    if os.name == "nt":
        base = Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "llm-free-rotator" / "cache.json"


class FileCache:
    """Single JSON file. Thread-safe within a process. Cross-process: last writer wins."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else _default_cache_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _read(self) -> Dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}

    def _write(self, data: Dict[str, Any]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            return self._read().get(key)

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            data = self._read()
            data[key] = value
            self._write(data)
