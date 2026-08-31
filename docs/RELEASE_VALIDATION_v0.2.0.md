# Release Validation — v0.2.0

## Components

- Core v0.3.0
- MCP v0.2.0
- Skill v0.2.0

## Offline validation

- Core: 20 / 20 tests passed
- MCP: 11 / 11 tests passed
- Python compile checks passed

## Provider-neutral validation

A local OpenAI-compatible HTTP endpoint was used to verify:

```text
REFERENCE_CLASSIFIER_* env
→ provider=auto
→ OpenAICompatibleProvider
→ HTTP request
→ reference policy analysis
→ cached policy reuse
→ image classification
```

No external credentials or paid API calls were used for this provider-neutral test.

## Previously validated MCP workflow

```text
Codex
→ Reference Classifier Skill
→ Reference Classifier MCP
→ Reference Classifier Core
→ vision provider
→ classification
→ checkpoint / resume
```

Validated behaviors include:

- theme package inspection
- reference policy analysis
- `classify_images`
- `classify_directory`
- resume after interruption
- Frozen Policy reuse
- API-call accounting
- automatic Skill triggering in Codex
- non-triggering on unrelated generic questions

## Provider caveat

Third-party providers can differ in multimodal compatibility even when they advertise OpenAI-compatible APIs.

Run a small smoke test before a large batch.
