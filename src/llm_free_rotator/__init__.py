"""llm-free-rotator: rotate across free-tier LLM models when one hits a rate limit."""

from .base import (
    ChatResult,
    FreeModel,
    Message,
    ProviderUnavailable,
    Rotator,
    ROTATE_SENTINELS,
    ROTATE_STATUSES,
)
from .cache import FileCache, MemoryCache
from .groq import GroqRotator
from .nvidia import NvidiaRotator
from .openrouter import OpenRouterRotator

__all__ = [
    "ChatResult",
    "FreeModel",
    "Message",
    "ProviderUnavailable",
    "Rotator",
    "ROTATE_SENTINELS",
    "ROTATE_STATUSES",
    "FileCache",
    "MemoryCache",
    "OpenRouterRotator",
    "GroqRotator",
    "NvidiaRotator",
]

__version__ = "0.1.0"
