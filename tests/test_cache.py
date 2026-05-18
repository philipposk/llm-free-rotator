from __future__ import annotations

from pathlib import Path

from llm_free_rotator import FileCache, MemoryCache


def test_memory_cache_roundtrip():
    c = MemoryCache()
    assert c.get("a") is None
    c.set("a", {"x": 1})
    assert c.get("a") == {"x": 1}


def test_file_cache_persists_across_instances(tmp_path: Path):
    p = tmp_path / "cache.json"
    c1 = FileCache(p)
    c1.set("k", [1, 2, 3])
    c2 = FileCache(p)
    assert c2.get("k") == [1, 2, 3]


def test_file_cache_handles_corrupt_file(tmp_path: Path):
    p = tmp_path / "cache.json"
    p.write_text("{not valid json}", encoding="utf-8")
    c = FileCache(p)
    assert c.get("anything") is None
    c.set("k", 1)
    assert c.get("k") == 1


def test_file_cache_atomic_write(tmp_path: Path):
    p = tmp_path / "c.json"
    c = FileCache(p)
    c.set("a", 1)
    # Atomic write replaces atomically; .tmp must not linger
    assert not p.with_suffix(".tmp").exists()
