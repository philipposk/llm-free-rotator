<div align="center">

# llm-free-rotator

**Rotate across free-tier LLM models when one hits a rate limit.**

[![PyPI](https://img.shields.io/pypi/v/llm-free-rotator.svg?label=pypi&logo=python&logoColor=white)](https://pypi.org/project/llm-free-rotator/)
[![CI](https://github.com/philipposk/llm-free-rotator/actions/workflows/test.yml/badge.svg)](https://github.com/philipposk/llm-free-rotator/actions/workflows/test.yml)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org)

Free LLM tiers have rate limits. When one model 429s, this tries the next.
Caches the model list, remembers what worked last, surfaces real errors.

[**Install**](#install)  ·  [**Quick start**](#quick-start)  ·  [**How it works**](#how-it-works)  ·  [**API**](#api)

</div>

---

## Why

Every free LLM tier — OpenRouter, Groq, NVIDIA NIM — has per-model rate limits.
A long task can blow through one model's quota mid-run. Switching models
manually is annoying. Existing libraries (LiteLLM, OpenRouter SDK) handle
provider fallback but not free-tier rotation _within_ one provider, with
sticky cursor and quota-aware retries.

This package is one focused thing:

> Give me a chat reply from a free model. If the first one's rate-limited,
> try the next. Tell me which model actually answered. Remember it for next time.

Two files of logic. No magic. No surprise dependencies.

## Install

```bash
pip install llm-free-rotator
```

Or straight from source while waiting for the next release:

```bash
pip install "git+https://github.com/philipposk/llm-free-rotator"
```

Only runtime dependency: `requests`. Python 3.9+.

## Quick start

> **Non-technical version:** Sign up for a free API key from
> [OpenRouter](https://openrouter.ai/keys), [Groq](https://console.groq.com/keys),
> or [NVIDIA Build](https://build.nvidia.com) — all have free tiers. Export
> the key, run the example, get a response.

```bash
export OPENROUTER_API_KEY=sk-or-v1-...
```

```python
from llm_free_rotator import OpenRouterRotator

r = OpenRouterRotator(api_key="sk-or-v1-...")
res = r.chat([{"role": "user", "content": "Explain TLS in one sentence."}])
print(res.text)
print(f"answered by: {res.model}")
```

That's it. The library:

1. Hit `/api/v1/models`, kept only the free + text-chat ones, ranked them
   by a curated preference list.
2. Tried the top model.
3. Returned the text + which model actually answered.

Next call starts from that same model (sticky cursor). If it 429s, you'll
get the next one.

### Other providers

```python
from llm_free_rotator import GroqRotator, NvidiaRotator

groq = GroqRotator(api_key=os.environ["GROQ_API_KEY"])
nv   = NvidiaRotator(api_key=os.environ["NVCF_API_KEY"])

groq.chat([{"role": "user", "content": "Hi"}])
nv.chat([{"role": "user", "content": "Hi"}])
```

### Command line

```bash
llm-rotate list                              # OpenRouter free models, ranked
llm-rotate list --provider groq              # same for Groq
llm-rotate chat "Say hi" --provider nvidia   # one-shot chat with rotation
llm-rotate chat "Hi" --model openai/gpt-oss-120b:free   # pin a specific model
```

## How it works

```
                    ┌─────────────────────────────┐
                    │  Rotator (per provider)     │
                    └──────────────┬──────────────┘
                                   │
   ┌───────────────────────────────┼──────────────────────────────┐
   │                               │                              │
   ▼                               ▼                              ▼
list_models()              chat(messages)                  cache (FileCache
                                   │                       or MemoryCache)
                                   │
                  ┌────────────────┼──────────────────┐
                  ▼                ▼                  ▼
              try model 1     try model 2  ...    raise RuntimeError
              (429? next)    (200? return)        (all exhausted)
```

**Pipeline per `.chat(...)` call:**

1. **Model list resolution.** If the cache holds a fresh list (TTL 1 hour),
   use it. Otherwise hit the provider's `/v1/models` endpoint, filter to
   pricing-zero + text-chat-capable, rank by the curated `PREF` table
   (unknown free models inherit weight 0.0 and sort alphabetically last).
2. **Pick a start point.** If we have a `last_used` model in cache and
   it's still in the list, start there (sticky cursor → cache locality).
   Otherwise start from the top of the ranked list.
3. **Walk the list.** For each model, call the provider's
   `/v1/chat/completions` with the request payload. On HTTP `200`, save
   the model as `last_used` and return a `ChatResult`. On HTTP `{429,
   502, 503, 504}`, move on. On any other HTTP error (e.g. `401`, `400`),
   raise immediately — those aren't rotation signals.
4. **All exhausted.** Raise `RuntimeError` listing what was tried.

**Filtering logic per provider:**

| Provider | Source | Excluded |
|---|---|---|
| OpenRouter | `/v1/models` filtered to `pricing.prompt == 0 && pricing.completion == 0` + `architecture.modality == "text->text"` | image, audio, vision-mixed |
| Groq | All models on `/v1/models` (Groq's dev tier is free) | Whisper STT, Orpheus TTS, prompt-guard, gpt-oss-safeguard, allam, compound (agents) |
| NVIDIA NIM | All models on `/v1/models` (build endpoint is free) | embeddings, rerankers, vision-only, guards, code-only specialists; deduplicates duplicates |

**Cache backends:**

- `FileCache` _(default)_ — single JSON file under `~/.cache/llm-free-rotator/cache.json`
  (or `$XDG_CACHE_HOME`, or `%LOCALAPPDATA%` on Windows). Thread-safe,
  atomic writes. Override with `$LLM_FREE_ROTATOR_CACHE`.
- `MemoryCache` — in-process dict. Useful for tests and short-lived scripts.
- **Bring your own.** Anything with `get(key)` and `set(key, value)` methods works.

## API

```python
from llm_free_rotator import (
    OpenRouterRotator,
    GroqRotator,
    NvidiaRotator,
    ChatResult,
    FreeModel,
    MemoryCache,
    FileCache,
)
```

### `Rotator(api_key, *, cache=None, cache_ttl=3600, timeout=60, extra_headers=None)`

Subclasses: `OpenRouterRotator`, `GroqRotator`, `NvidiaRotator`.

| Argument | Default | What |
|---|---|---|
| `api_key` | _required_ | Provider API key. |
| `cache` | `FileCache()` | Where to persist model list + cursor. |
| `cache_ttl` | `3600` | Seconds before model list is re-fetched. |
| `timeout` | `60` | Per-HTTP-call timeout. |
| `extra_headers` | `{}` | Merged into every HTTP request. |

`OpenRouterRotator` also accepts `app_url=` and `app_name=` which become
`HTTP-Referer` and `X-Title` headers (OpenRouter uses these for attribution
and to show your app on its leaderboard).

#### `.chat(messages, *, model="free-rotate", max_tokens=1024, temperature=0.7, skip=None) -> ChatResult`

- `messages` — list of `{"role": ..., "content": ...}` dicts.
- `model` — either `"free-rotate"` (or `"free-rotation"` / `"rotate-free"`)
  to use rotation, **or** a specific model id like
  `"openai/gpt-oss-120b:free"` to skip rotation entirely.
- `skip` — set of model ids to exclude from this call's rotation.

#### `.get_models(force_refresh=False) -> list[FreeModel]`

Returns the cached + ranked free-model list. Hits the network only if
the cache is stale or `force_refresh=True`.

#### `.list_models() -> list[FreeModel]`

Always hits the network. Override in subclasses to support new providers.

### `ChatResult`

```python
@dataclass
class ChatResult:
    text: str
    model: str            # model that actually answered
    provider: str         # "openrouter" | "groq" | "nvidia"
    prompt_tokens: int
    completion_tokens: int
    raw: dict             # full provider response body
```

## Add a new provider

Subclass `Rotator`, define the four class attrs and one method:

```python
import requests
from llm_free_rotator import Rotator, FreeModel
from llm_free_rotator.base import rank

class MyRotator(Rotator):
    PROVIDER = "my-llm-host"
    BASE_URL = "https://my-llm-host/v1/chat/completions"
    PREF = {"foo/big-model": 10.0, "foo/small-model": 1.0}

    def list_models(self):
        r = requests.get("https://my-llm-host/v1/models", headers=self._headers(), timeout=15)
        r.raise_for_status()
        return rank([
            FreeModel(id=m["id"], context_length=m.get("context_length", 0), weight=self.PREF.get(m["id"], 0.0))
            for m in r.json()["data"]
            if m.get("free") and m.get("type") == "chat"
        ])
```

If the host's chat endpoint isn't OpenAI-compatible, also override
`_chat_one()`.

## FAQ

**Will this make my requests faster?** No. Calls go to the same models as
before. It just means a single 429 doesn't kill your run.

**Does it use my paid credits?** No, by design. The model filter
excludes anything with non-zero pricing. If you want paid models, you don't
need this — call them directly.

**Does it work with LangChain / LiteLLM?** Not directly. You can wrap a
rotator and feed `ChatResult.text` into either. PRs welcome.

**Streaming?** Not yet. Free tiers de-prioritise streaming so it would
slow rotation decisions. Open an issue if you need it.

**What's `last_used` for?** Cache locality. If a model just answered you,
it's more likely to answer the next call within the same minute — fewer
attempts on average. We do _not_ pin to it; we just start there.

## Releasing

This project uses [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/)
via GitHub Actions — no API tokens stored in the repo.

```bash
# bump version in pyproject.toml + CHANGELOG.md, then:
git tag v0.1.0
git push origin v0.1.0
gh release create v0.1.0 --generate-notes
```

The release event triggers `.github/workflows/publish.yml` which builds
the sdist + wheel and uploads via OIDC.

Manual fallback (one-off) — needs a PyPI account + API token from
https://pypi.org/manage/account/token/ :

```bash
pip install build twine
python -m build
twine upload dist/*
```

## Status

Tested against current (May 2026) free-tier model lists on all three
providers. The `PREF` tables are curated by hand; PRs to bump weights or
add models welcome.

## License

[MIT](LICENSE) © philipposk
