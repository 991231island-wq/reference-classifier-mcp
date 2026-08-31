# Upgrade from v0.1.2

Old stack:

```text
Core v0.2.3
MCP v0.1.2
Skill v0.1.x
```

New stack:

```text
Core v0.3.0
MCP v0.2.0
Skill v0.2.0
```

## Main change

The project no longer assumes ModelScope/Qwen as the default backend.

The recommended integration is now BYOM:

```text
REFERENCE_CLASSIFIER_PROVIDER=openai-compatible
REFERENCE_CLASSIFIER_MODEL=...
REFERENCE_CLASSIFIER_BASE_URL=...
REFERENCE_CLASSIFIER_API_KEY=...
```

## Backward compatibility

ModelScope remains supported through:

```text
REFERENCE_CLASSIFIER_PROVIDER=modelscope
MODELSCOPE_TOKEN=...
```

Existing `.album-theme.zip` packages remain compatible.

## Upgrade an existing virtual environment

Exit Codex first so the MCP executable is not locked by Windows.

Then install the new wheels:

```powershell
python -m pip install --upgrade --force-reinstall `
  ".\reference_classifier_core-0.3.0-py3-none-any.whl" `
  ".\reference_classifier_mcp-0.2.0-py3-none-any.whl"
```

Then:

```powershell
reference-classifier-mcp-selftest
```
