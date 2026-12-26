# llm-free-rotator — Keep Free AI Models Working

A small helper for people who use free AI chat models in their own programs. Free AI services put a cap on how often you can use each model, and a long job can hit that limit partway through. This tool automatically jumps to the next free model when one gets cut off, so your work doesn't grind to a halt — and it tells you which model actually answered.

## What it does
- Sends your message to a free AI model and gives you the reply
- If that model is temporarily out of free usage, automatically tries the next one
- Tells you which model actually answered
- Remembers what worked last time so the next request is quicker
- Works with three free AI services: OpenRouter, Groq, and NVIDIA NIM
- Caps OpenRouter text routing at zero for prompt tokens, completion tokens and per-request fees. Groq and NVIDIA account billing still depends on your provider plan.
- Can be used inside your own code or from the command line

## Status
Working tool, published for Python developers (a "package" you install). Tested against the free model lists of all three services as of May 2026.

---
### For developers
Python 3.9+ package. Only runtime dependency: `requests`.

```bash
pip install llm-free-rotator
```

```python
from llm_free_rotator import OpenRouterRotator
r = OpenRouterRotator(api_key="sk-or-v1-...")
res = r.chat([{"role": "user", "content": "Explain TLS in one sentence."}])
print(res.text, res.model)
```

Per `.chat()`: resolves a free + text-chat model list (cached 1h, ranked by a curated `PREF` table), starts from a sticky `last_used` cursor, walks the list retrying on `429/502/503/504` and raising on other errors. Subclasses: `OpenRouterRotator`, `GroqRotator`, `NvidiaRotator`. Cache backends: `FileCache` (default, `~/.cache/llm-free-rotator/`) or `MemoryCache`, or bring your own. CLI: `llm-rotate list` / `llm-rotate chat "..." --provider groq`.

**Pinning an OpenRouter model.** Every explicit ID, including `:free`, must appear in a fresh free-text catalog lookup. Paid, retired, unknown and stacked add-on variants are rejected. If discovery is unavailable, no chat is sent. Pinning still uses only the requested model; it does not try a substitute. Both pinned and automatically rotated chat requests send the same [server-side zero price limits](https://openrouter.ai/docs/guides/routing/provider-selection#max-price). If no endpoint meets those limits, the request fails rather than relaxing them. These limits apply to these text-chat model requests, not unrelated account charges. Groq and NVIDIA do not receive OpenRouter-specific parameters.

Add a provider by subclassing `Rotator` (set `PROVIDER`, `BASE_URL`, `PREF`, implement `list_models()`). Releases publish to PyPI via GitHub Actions Trusted Publishing on a `v*` tag. MIT licensed © philipposk. Full API reference and FAQ were in the prior README; key details preserved above.
