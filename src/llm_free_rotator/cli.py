"""Tiny CLI: `llm-rotate list|chat`.

Examples
    llm-rotate list                              # OpenRouter (default)
    llm-rotate list --provider groq
    llm-rotate chat "Say hi" --provider nvidia
    llm-rotate chat "Hello" --provider openrouter --model openai/gpt-oss-120b:free
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

from .base import ModelNotFree
from .groq import GroqRotator
from .nvidia import NvidiaRotator
from .openrouter import OpenRouterRotator


_ENV = {
    "openrouter": "OPENROUTER_API_KEY",
    "groq": "GROQ_API_KEY",
    "nvidia": "NVCF_API_KEY",
}


def _rotator(provider: str):
    key = os.getenv(_ENV[provider])
    if not key:
        print(f"error: {_ENV[provider]} not set", file=sys.stderr)
        sys.exit(2)
    return {"openrouter": OpenRouterRotator, "groq": GroqRotator, "nvidia": NvidiaRotator}[provider](api_key=key)


def cmd_list(args: argparse.Namespace) -> int:
    r = _rotator(args.provider)
    models = r.get_models(force_refresh=args.refresh)
    last = r._last_used() or "—"
    print(f"# {args.provider}: {len(models)} free models  (last used: {last})")
    for m in models:
        print(f"  {m.weight:5.1f}  ctx={m.context_length:>7d}  {m.id}")
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    r = _rotator(args.provider)
    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": args.prompt})
    try:
        res = r.chat(messages, model=args.model, max_tokens=args.max_tokens, temperature=args.temperature)
    except ModelNotFree as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(res.text)
    print(
        f"[provider={res.provider} model={res.model} "
        f"prompt={res.prompt_tokens} completion={res.completion_tokens}]",
        file=sys.stderr,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llm-rotate", description="Rotate across free-tier LLM models")
    sub = p.add_subparsers(dest="cmd", required=True)

    lst = sub.add_parser("list", help="Show the discovered free model list (cached)")
    lst.add_argument("--provider", choices=("openrouter", "groq", "nvidia"), default="openrouter")
    lst.add_argument("--refresh", action="store_true", help="Force re-fetch from the provider")
    lst.set_defaults(func=cmd_list)

    ch = sub.add_parser("chat", help="One-shot chat with rotation")
    ch.add_argument("prompt", help="User prompt")
    ch.add_argument("--provider", choices=("openrouter", "groq", "nvidia"), default="openrouter")
    ch.add_argument("--model", default="free-rotate", help="Model id, or `free-rotate` to rotate")
    ch.add_argument("--system", default=None, help="Optional system prompt")
    ch.add_argument("--max-tokens", type=int, default=256)
    ch.add_argument("--temperature", type=float, default=0.3)
    ch.set_defaults(func=cmd_chat)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
