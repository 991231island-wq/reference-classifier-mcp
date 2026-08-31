# Changelog

## 0.3.0

- Removed the global Qwen default from `ReferenceClassifier`.
- Added provider-neutral `ProviderSettings` / `build_provider` helpers.
- Added `provider=auto` resolution using `REFERENCE_CLASSIFIER_*` environment variables.
- Kept ModelScope as an optional preset and legacy compatibility path.
- Retained OpenAI-compatible multimodal chat-completions support.
- Kept adaptive batching, checkpoint/resume, Policy freeze, ranked export, and API-call accounting unchanged.

## 0.2.3

- Added reusable initial Frozen Policy support for batch runs.
- Added API-call accounting improvements used by MCP policy cache/resume workflows.
