# Changelog

## 0.2.0

- Added provider-neutral BYOM configuration via `REFERENCE_CLASSIFIER_*` variables.
- Changed MCP tool defaults from ModelScope/Qwen to `provider=auto` with no global default model.
- OpenAI-compatible endpoints are now the primary generic integration path.
- ModelScope remains an optional preset and backward-compatible configuration path.
- Kept Policy Cache, checkpoint resume, adaptive splitting and API-call accounting behavior.
- No provider secret is exposed in tool output.

## 0.1.2

- Fixed `classify_images` and `resume_classification` integration.
- Added in-process Frozen Policy reuse for later classification calls.
- Added API-call accounting and structured tool errors.
