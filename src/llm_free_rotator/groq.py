"""Groq free dev-tier rotation."""
from __future__ import annotations

import re
from typing import List

import requests

from .base import FreeModel, Rotator, rank


API_MODELS = "https://api.groq.com/openai/v1/models"

_PREF = {
    "openai/gpt-oss-120b": 10.0,
    "meta-llama/llama-4-scout-17b-16e-instruct": 9.5,
    "llama-3.3-70b-versatile": 9.0,
    "qwen/qwen3-32b": 8.0,
    "openai/gpt-oss-20b": 7.0,
    "llama-3.1-8b-instant": 6.0,
}

# Drop non-chat-text models (Whisper STT, Orpheus TTS, guard models, agent products).
_EXCLUDE_RE = re.compile(r"(?:^whisper|orpheus|prompt-guard|safeguard|allam|compound)", re.IGNORECASE)


class GroqRotator(Rotator):
    PROVIDER = "groq"
    BASE_URL = "https://api.groq.com/openai/v1/chat/completions"
    PREF = _PREF

    def list_models(self) -> List[FreeModel]:
        r = requests.get(API_MODELS, headers=self._headers(), timeout=15)
        r.raise_for_status()
        out: List[FreeModel] = []
        for rec in r.json().get("data", []):
            mid = rec.get("id") or ""
            if not mid or _EXCLUDE_RE.search(mid):
                continue
            ctx = int(rec.get("context_window") or rec.get("context_length") or 0)
            out.append(FreeModel(id=mid, context_length=ctx, weight=_PREF.get(mid, 0.0)))
        return rank(out)
