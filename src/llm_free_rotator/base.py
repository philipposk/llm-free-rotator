"""Core types and the Rotator ABC.

Decoupled from any specific storage. A Rotator subclass supplies:
- PROVIDER name (string slug used as a cache key)
- PREF dict of model_id → weight (higher = preferred)
- list_models(api_key) -> list[FreeModel]
- _chat_one(messages, model, max_tokens, temperature) -> ChatResult

`chat()` picks a starting model (last-used or top-preference), tries it,
rotates on configured HTTP statuses, and returns the first ChatResult.
"""
from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, TypedDict

import requests

logger = logging.getLogger(__name__)


class Message(TypedDict):
    role: str
    content: str


@dataclass
class ChatResult:
    text: str
    model: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class FreeModel:
    id: str
    context_length: int = 0
    weight: float = 0.0


class ModelNotFree(ValueError):
    """A pinned model does not meet the provider's free-routing policy."""


class ProviderUnavailable(Exception):
    """Raised when no API key is configured."""


# HTTP statuses that trigger rotation to the next model.
ROTATE_STATUSES: Set[int] = {429, 502, 503, 504}

# Model-id sentinels callers can pass to chat() to mean "rotate, you pick".
ROTATE_SENTINELS = frozenset({"free-rotate", "free-rotation", "rotate-free"})

DEFAULT_CACHE_TTL = 3600  # seconds


class Rotator(ABC):
    PROVIDER: str = "base"
    PREF: Dict[str, float] = {}
    BASE_URL: str = ""  # chat-completion endpoint URL

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        cache=None,
        cache_ttl: int = DEFAULT_CACHE_TTL,
        timeout: int = 60,
        extra_headers: Optional[Dict[str, str]] = None,
    ):
        if api_key is None:
            raise ProviderUnavailable(f"{self.PROVIDER}: api_key required")
        self.api_key = api_key
        from .cache import FileCache  # local import keeps this file dep-light
        self.cache = cache if cache is not None else FileCache()
        self.cache_ttl = cache_ttl
        self.timeout = timeout
        self.extra_headers = extra_headers or {}

    # ---------- abstract ----------

    @abstractmethod
    def list_models(self) -> List[FreeModel]:
        """Hit the provider's models endpoint and return a ranked free-only list."""

    # ---------- HTTP (OpenAI-compatible default — override for non-OAI shapes) ----------

    def _headers(self) -> Dict[str, str]:
        h = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        h.update(self.extra_headers)
        return h

    def _validate_pin(self, model: str) -> None:
        """Provider-specific admission check for named chat models."""

    def _routing_options(self) -> Dict[str, Any]:
        """Additional provider routing parameters for every outgoing request."""
        return {}

    def _chat_one(
        self,
        messages: List[Message],
        model: str,
        max_tokens: int,
        temperature: float,
    ) -> ChatResult:
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            **self._routing_options(),
        }
        resp = requests.post(self.BASE_URL, headers=self._headers(), json=payload, timeout=self.timeout)
        resp.raise_for_status()
        body = resp.json()
        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError(f"{self.PROVIDER}: empty choices in response")
        usage = body.get("usage") or {}
        return ChatResult(
            text=choices[0]["message"]["content"],
            model=body.get("model", model),
            provider=self.PROVIDER,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            raw=body,
        )

    # ---------- cache ----------

    def _cache_key_models(self) -> str:
        return f"{self.PROVIDER}.models"

    def _cache_key_cursor(self) -> str:
        return f"{self.PROVIDER}.last_used"

    def get_models(self, force_refresh: bool = False) -> List[FreeModel]:
        cached = self.cache.get(self._cache_key_models())
        if cached and not force_refresh:
            models = [FreeModel(**m) for m in cached.get("models", [])]
            if models and time.time() - cached.get("ts", 0) < self.cache_ttl:
                return models
        models = self.list_models()
        self.cache.set(self._cache_key_models(), {"ts": time.time(), "models": [m.__dict__ for m in models]})
        return models

    def _last_used(self) -> Optional[str]:
        return self.cache.get(self._cache_key_cursor()) or None

    def _set_last_used(self, model_id: str) -> None:
        self.cache.set(self._cache_key_cursor(), model_id)

    # ---------- rotation ----------

    def _ordered(self, models: List[FreeModel], last_used: Optional[str]) -> List[FreeModel]:
        if not last_used:
            return list(models)
        ids = [m.id for m in models]
        if last_used not in ids:
            return list(models)
        idx = ids.index(last_used)
        return models[idx:] + models[:idx]

    def chat(
        self,
        messages: List[Message],
        *,
        model: str = "free-rotate",
        max_tokens: int = 1024,
        temperature: float = 0.7,
        skip: Optional[Set[str]] = None,
    ) -> ChatResult:
        """Chat. If `model` is a rotation sentinel, walk the free list; else call the named model directly."""
        if model not in ROTATE_SENTINELS:
            self._validate_pin(model)
            return self._chat_one(messages, model, max_tokens, temperature)

        skip = set(skip or [])
        models = self.get_models()
        if not models:
            raise RuntimeError(f"{self.PROVIDER}: no free models available")
        ordered = self._ordered(models, self._last_used())
        errors: List[str] = []
        for m in ordered:
            if m.id in skip:
                continue
            try:
                res = self._chat_one(messages, m.id, max_tokens, temperature)
                self._set_last_used(m.id)
                logger.info("%s rotate: %s -> ok", self.PROVIDER, m.id)
                return res
            except requests.exceptions.HTTPError as e:
                status = e.response.status_code if e.response is not None else 0
                if status in ROTATE_STATUSES:
                    errors.append(f"{m.id}:{status}")
                    logger.info("%s rotate: %s -> %s, next", self.PROVIDER, m.id, status)
                    continue
                raise
            except requests.exceptions.RequestException as e:
                errors.append(f"{m.id}:{type(e).__name__}")
                logger.info("%s rotate: %s -> %s, next", self.PROVIDER, m.id, type(e).__name__)
                continue

        raise RuntimeError(
            f"{self.PROVIDER}: all free models rate-limited or unavailable. Tried: " + " | ".join(errors)
        )


# Helpers reused by subclasses


def is_text_chat_openrouter_shape(rec: dict) -> bool:
    arch = rec.get("architecture") or {}
    inp = arch.get("input_modalities") or []
    out = arch.get("output_modalities") or []
    modality = arch.get("modality") or ""
    if inp and ("text" not in inp or "image" in inp or "audio" in inp):
        return False
    if out and "text" not in out:
        return False
    if modality and modality != "text->text":
        return False
    return True


def rank(models: List[FreeModel]) -> List[FreeModel]:
    models.sort(key=lambda m: (-m.weight, m.id))
    return models
