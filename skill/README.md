# Reference Classifier Skill v0.2.0

Agent Skill for orchestrating the provider-neutral Reference Classifier workflow.

## What this Skill adds

The MCP server provides executable tools. The Skill provides the decision layer:

- when to inspect vs analyze
- when to reuse a Frozen Policy
- when to classify files vs directories
- when to resume from checkpoint
- how to avoid duplicate API calls
- how to report API-call accounting
- how to respect the user's chosen vision-model provider

## Bring Your Own Vision Model

The Skill does **not** bind users to ModelScope or Qwen. It normally lets MCP use `provider=auto`.

Recommended generic MCP environment configuration:

```text
REFERENCE_CLASSIFIER_PROVIDER=openai-compatible
REFERENCE_CLASSIFIER_MODEL=your-vision-model-id
REFERENCE_CLASSIFIER_BASE_URL=https://your-provider.example/v1/chat/completions
REFERENCE_CLASSIFIER_API_KEY=your-secret
```

ModelScope remains an optional preset for users who want it.

The Skill never needs the user's API key inside `SKILL.md`; secrets belong in the MCP host/environment.

## Dependency

Reference Classifier MCP:
https://github.com/991231island-wq/reference-classifier-mcp

Expected tools:
- `inspect_theme_package`
- `analyze_theme_package`
- `classify_images`
- `classify_directory`
- `resume_classification`

Designed for:
- Reference Classifier MCP v0.2.0
- Reference Classifier Core v0.3.0
