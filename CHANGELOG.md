# Changelog

All notable changes to **llm-free-rotator** are recorded here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- OpenRouter: check every pinned model against a fresh free-text catalog and refuse retired, paid, unknown or stacked add-on variants. Every chat request now caps token and per-request model prices at zero, even when the discovered list is cached.

## [0.1.0] — 2026-05-18

Initial release.

### Added
- `Rotator` ABC with sticky-cursor rotation across HTTP statuses `{429, 502, 503, 504}`.
- `OpenRouterRotator` — filters `/v1/models` to pricing-zero + `text->text` modality. 21 free models live on the OpenRouter free tier at release.
- `GroqRotator` — filters out Whisper, Orpheus TTS, prompt-guard, safeguard, allam, compound (agent) entries.
- `NvidiaRotator` — filters out embeddings, rerankers, vision-only, guards, and code-only specialists; deduplicates the integrate endpoint's repeats.
- `FileCache` (default, JSON file under `~/.cache/llm-free-rotator/`), `MemoryCache`, and a duck-typed cache protocol so any `get(key) / set(key, value)` object works.
- `ChatResult` and `FreeModel` dataclasses, `ROTATE_SENTINELS` (`"free-rotate" | "free-rotation" | "rotate-free"`).
- `llm-rotate` CLI: `list`, `chat`, both with `--provider {openrouter,groq,nvidia}` and `--refresh`.
- 13 pytest cases; GitHub Actions matrix on Python 3.9–3.12.
