from __future__ import annotations

import pytest
import requests

from llm_free_rotator import MemoryCache, GroqRotator, NvidiaRotator, OpenRouterRotator


class _FakeResp:
    def __init__(self, payload, status=200):
        self._p = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} fake", response=self)

    def json(self):
        return self._p


# ---------- OpenRouter ----------


def test_openrouter_filters_audio_and_vision(monkeypatch):
    def fake_get(url, headers=None, timeout=None):
        return _FakeResp({"data": [
            {"id": "openai/gpt-oss-120b:free", "context_length": 131072,
             "pricing": {"prompt": "0", "completion": "0"},
             "architecture": {"modality": "text->text", "input_modalities": ["text"], "output_modalities": ["text"]}},
            {"id": "audio:free", "pricing": {"prompt": "0", "completion": "0"},
             "architecture": {"modality": "audio->audio", "input_modalities": ["audio"], "output_modalities": ["audio"]}},
            {"id": "vision:free", "pricing": {"prompt": "0", "completion": "0"},
             "architecture": {"modality": "text+image->text", "input_modalities": ["text", "image"], "output_modalities": ["text"]}},
            {"id": "paid:nofree", "pricing": {"prompt": "0.001", "completion": "0.002"},
             "architecture": {"modality": "text->text", "input_modalities": ["text"], "output_modalities": ["text"]}},
        ]})
    monkeypatch.setattr(requests, "get", fake_get)

    r = OpenRouterRotator(api_key="sk-test", cache=MemoryCache())
    models = r.list_models()
    ids = [m.id for m in models]
    assert ids == ["openai/gpt-oss-120b:free"]


def test_rotate_skips_429(monkeypatch):
    def fake_get(url, headers=None, timeout=None):
        return _FakeResp({"data": [
            {"id": "openai/gpt-oss-120b:free",
             "pricing": {"prompt": "0", "completion": "0"},
             "architecture": {"modality": "text->text", "input_modalities": ["text"], "output_modalities": ["text"]}},
            {"id": "z-ai/glm-4.5-air:free",
             "pricing": {"prompt": "0", "completion": "0"},
             "architecture": {"modality": "text->text", "input_modalities": ["text"], "output_modalities": ["text"]}},
        ]})
    monkeypatch.setattr(requests, "get", fake_get)

    calls = []
    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(json["model"])
        if json["model"] == "openai/gpt-oss-120b:free":
            return _FakeResp({}, status=429)
        return _FakeResp({"choices": [{"message": {"content": "ok"}}], "model": json["model"],
                          "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
    monkeypatch.setattr(requests, "post", fake_post)

    r = OpenRouterRotator(api_key="sk-test", cache=MemoryCache())
    res = r.chat([{"role": "user", "content": "x"}])
    assert res.text == "ok"
    assert calls == ["openai/gpt-oss-120b:free", "z-ai/glm-4.5-air:free"]


def test_sticky_cursor_starts_from_last_used(monkeypatch):
    def fake_get(url, headers=None, timeout=None):
        return _FakeResp({"data": [
            {"id": "openai/gpt-oss-120b:free", "pricing": {"prompt": "0", "completion": "0"},
             "architecture": {"modality": "text->text", "input_modalities": ["text"], "output_modalities": ["text"]}},
            {"id": "z-ai/glm-4.5-air:free", "pricing": {"prompt": "0", "completion": "0"},
             "architecture": {"modality": "text->text", "input_modalities": ["text"], "output_modalities": ["text"]}},
        ]})
    monkeypatch.setattr(requests, "get", fake_get)

    calls = []
    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(json["model"])
        return _FakeResp({"choices": [{"message": {"content": "ok"}}], "model": json["model"],
                          "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
    monkeypatch.setattr(requests, "post", fake_post)

    cache = MemoryCache()
    r1 = OpenRouterRotator(api_key="sk-test", cache=cache)
    r1._set_last_used("z-ai/glm-4.5-air:free")
    r2 = OpenRouterRotator(api_key="sk-test", cache=cache)  # shared cache
    r2.chat([{"role": "user", "content": "x"}])
    assert calls[0] == "z-ai/glm-4.5-air:free"


def test_all_fail_raises(monkeypatch):
    def fake_get(url, headers=None, timeout=None):
        return _FakeResp({"data": [
            {"id": "a:free", "pricing": {"prompt": "0", "completion": "0"},
             "architecture": {"modality": "text->text", "input_modalities": ["text"], "output_modalities": ["text"]}},
            {"id": "b:free", "pricing": {"prompt": "0", "completion": "0"},
             "architecture": {"modality": "text->text", "input_modalities": ["text"], "output_modalities": ["text"]}},
        ]})
    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(requests, "post", lambda *a, **k: _FakeResp({}, status=429))

    r = OpenRouterRotator(api_key="sk-test", cache=MemoryCache())
    with pytest.raises(RuntimeError, match="rate-limited"):
        r.chat([{"role": "user", "content": "x"}])


def test_named_model_uses_only_the_verified_pin(monkeypatch):
    named = "meta-llama/llama-3.3-70b-instruct:free"
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: _FakeResp({"data": [
        {"id": other, "pricing": {"prompt": "0", "completion": "0"}}
        for other in ("openai/gpt-oss-120b:free", named)
    ]}))
    monkeypatch.setattr(
        requests, "post",
        lambda url, headers=None, json=None, timeout=None: _FakeResp(
            {"choices": [{"message": {"content": "direct"}}], "model": json["model"],
             "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
        ),
    )
    r = OpenRouterRotator(api_key="sk-test", cache=MemoryCache())
    res = r.chat([{"role": "user", "content": "x"}], model="meta-llama/llama-3.3-70b-instruct:free")
    assert res.text == "direct"
    assert res.model == named


def test_non_rotate_status_surfaced_immediately(monkeypatch):
    def fake_get(url, headers=None, timeout=None):
        return _FakeResp({"data": [
            {"id": "a:free", "pricing": {"prompt": "0", "completion": "0"},
             "architecture": {"modality": "text->text", "input_modalities": ["text"], "output_modalities": ["text"]}},
        ]})
    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(requests, "post", lambda *a, **k: _FakeResp({"error": "bad"}, status=401))
    r = OpenRouterRotator(api_key="sk-test", cache=MemoryCache())
    with pytest.raises(requests.HTTPError):
        r.chat([{"role": "user", "content": "x"}])


# ---------- Groq ----------


def test_groq_excludes_whisper_orpheus_guards(monkeypatch):
    def fake_get(url, headers=None, timeout=None):
        return _FakeResp({"data": [
            {"id": "openai/gpt-oss-120b", "context_window": 131072},
            {"id": "whisper-large-v3"},
            {"id": "canopylabs/orpheus-v1-english"},
            {"id": "meta-llama/llama-prompt-guard-2-22m"},
            {"id": "groq/compound-mini"},
            {"id": "llama-3.3-70b-versatile", "context_window": 131072},
        ]})
    monkeypatch.setattr(requests, "get", fake_get)

    r = GroqRotator(api_key="gsk-test", cache=MemoryCache())
    ids = [m.id for m in r.list_models()]
    assert "openai/gpt-oss-120b" in ids
    assert "llama-3.3-70b-versatile" in ids
    for bad in ("whisper-large-v3", "canopylabs/orpheus-v1-english",
                "meta-llama/llama-prompt-guard-2-22m", "groq/compound-mini"):
        assert bad not in ids


# ---------- NVIDIA ----------


def test_nvidia_excludes_vision_embed_code_and_dedupes(monkeypatch):
    def fake_get(url, headers=None, timeout=None):
        return _FakeResp({"data": [
            {"id": "meta/llama-3.3-70b-instruct"},
            {"id": "meta/llama-3.3-70b-instruct"},  # duplicate
            {"id": "meta/llama-3.2-11b-vision-instruct"},
            {"id": "baai/bge-m3"},
            {"id": "google/codegemma-7b"},
            {"id": "bigcode/starcoder2-15b"},
            {"id": "ibm/granite-34b-code-instruct"},
            {"id": "nvidia/llama-3.1-nemotron-70b-instruct"},
        ]})
    monkeypatch.setattr(requests, "get", fake_get)

    r = NvidiaRotator(api_key="nv-test", cache=MemoryCache())
    ids = [m.id for m in r.list_models()]
    assert ids.count("meta/llama-3.3-70b-instruct") == 1
    assert "nvidia/llama-3.1-nemotron-70b-instruct" in ids
    for bad in ("meta/llama-3.2-11b-vision-instruct", "baai/bge-m3",
                "google/codegemma-7b", "bigcode/starcoder2-15b",
                "ibm/granite-34b-code-instruct"):
        assert bad not in ids


# ---------- cross-provider ----------


def test_provider_caches_isolated():
    cache = MemoryCache()
    g = GroqRotator(api_key="gsk", cache=cache)
    n = NvidiaRotator(api_key="nv", cache=cache)
    g._set_last_used("openai/gpt-oss-120b")
    n._set_last_used("meta/llama-3.3-70b-instruct")
    assert g._last_used() == "openai/gpt-oss-120b"
    assert n._last_used() == "meta/llama-3.3-70b-instruct"
