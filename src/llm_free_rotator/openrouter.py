"""OpenRouter free-tier rotation."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List

import requests

from .base import FreeModel, ModelNotFree, Rotator, is_text_chat_openrouter_shape, rank


API_MODELS = "https://openrouter.ai/api/v1/models"

_PREF = {
    "openai/gpt-oss-120b:free": 10.0,
    "nvidia/nemotron-3-super-120b-a12b:free": 9.5,
    "nousresearch/hermes-3-llama-3.1-405b:free": 9.0,
    "z-ai/glm-4.5-air:free": 9.0,
    "qwen/qwen3-next-80b-a3b-instruct:free": 8.5,
    "meta-llama/llama-3.3-70b-instruct:free": 8.0,
    "minimax/minimax-m2.5:free": 7.5,
    "qwen/qwen3-coder:free": 7.0,
    "deepseek/deepseek-v4-flash:free": 6.5,
    "google/gemma-4-31b-it:free": 6.0,
    "google/gemma-4-26b-a4b-it:free": 5.5,
    "openai/gpt-oss-20b:free": 5.0,
    "cognitivecomputations/dolphin-mistral-24b-venice-edition:free": 4.5,
    "arcee-ai/trinity-large-thinking:free": 4.0,
    "nvidia/nemotron-3-nano-30b-a3b:free": 3.5,
    "nvidia/nemotron-nano-12b-v2-vl:free": 3.0,
    "nvidia/nemotron-nano-9b-v2:free": 2.5,
    "meta-llama/llama-3.2-3b-instruct:free": 2.0,
}


def _is_free(rec: dict) -> bool:
    p = rec.get("pricing")
    if not isinstance(p, dict):
        return False
    # OpenRouter treats an omitted per-request fee as zero, but token prices
    # must be explicit. Exact decimals avoid rounding a small fee to zero.
    try:
        return all(Decimal(str(value)).is_zero()
                   for value in (p["prompt"], p["completion"], p.get("request", 0)))
    except (InvalidOperation, KeyError, ValueError):
        return False


class OpenRouterRotator(Rotator):
    PROVIDER = "openrouter"
    BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
    PREF = _PREF

    def __init__(self, api_key: str, *, app_url: str = "", app_name: str = "", **kwargs):
        # OpenRouter recommends sending HTTP-Referer + X-Title for attribution.
        headers = {}
        if app_url:
            headers["HTTP-Referer"] = app_url
        if app_name:
            headers["X-Title"] = app_name
        super().__init__(api_key, extra_headers=headers, **kwargs)

    def _validate_pin(self, model: str) -> None:
        # A suffix is not proof: a model might be unlisted or retired. Check
        # fresh discovery for explicit pins; do not authorize from a stale cache.
        plain_or_free = ":" not in model or (model.endswith(":free") and model.count(":") == 1)
        if plain_or_free and any(m.id == model for m in self.list_models()):
            return
        raise ModelNotFree(f"{self.PROVIDER}: {model!r} is not a verified free text model")

    def _routing_options(self) -> Dict[str, Any]:
        # Discovery is cached; eligibility must also be enforced at dispatch.
        return {"provider": {"max_price": {"prompt": 0, "completion": 0, "request": 0}}}

    def list_models(self) -> List[FreeModel]:
        r = requests.get(API_MODELS, headers=self._headers(), timeout=15)
        r.raise_for_status()
        out: List[FreeModel] = []
        for rec in r.json().get("data", []):
            if not _is_free(rec) or not is_text_chat_openrouter_shape(rec):
                continue
            mid = rec["id"]
            out.append(
                FreeModel(
                    id=mid,
                    context_length=int(rec.get("context_length") or 0),
                    weight=_PREF.get(mid, 0.0),
                )
            )
        return rank(out)
