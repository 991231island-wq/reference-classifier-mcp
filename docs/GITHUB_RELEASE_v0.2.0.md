# Reference Classifier v0.2.0 — BYOM Multi-Provider

Reference Classifier is now provider-agnostic.

## Major update

ModelScope / Qwen is no longer the required default backend.

Users can bring their own multimodal vision model through an OpenAI-compatible API.

## Included

- Reference Classifier Core v0.3.0
- Reference Classifier MCP v0.2.0
- Reference Classifier Skill v0.2.0

## New

- BYOM — Bring Your Own Vision Model
- OpenAI-compatible multimodal provider
- Provider auto resolution
- Custom API key / base URL / model ID
- ModelScope retained as an optional compatibility preset
- Provider-independent API-call accounting
- Frozen Policy cache
- Checkpoint / Resume
- Adaptive batching

## Architecture

```text
Natural Language
→ Reference Classifier Skill
→ Reference Classifier MCP
→ Reference Classifier Core
→ Your Vision Model API
```

## Validation

- Core: 20 / 20 tests passed
- MCP: 11 / 11 tests passed
- local OpenAI-compatible HTTP E2E passed
- Codex Skill → MCP orchestration previously validated
