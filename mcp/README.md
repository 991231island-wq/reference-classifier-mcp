# Reference Classifier MCP v0.2.0

Provider-neutral MCP server for **reference-guided visual classification**.

Give an AI agent a portable `.album-theme.zip` containing theme names, reference images and optional guidance. The server can analyze those references into a reusable Frozen Policy, classify explicit images or whole directories, resume interrupted jobs, and report API-call counts.

## The important change in v0.2.0: Bring Your Own Vision Model

Reference Classifier is no longer presented as a ModelScope/Qwen-bound tool.

The default runtime mode is now `auto`, and users can bring any vision model exposed through an **OpenAI-compatible `chat/completions` endpoint** by configuring four provider-neutral variables:

```text
REFERENCE_CLASSIFIER_PROVIDER=openai-compatible
REFERENCE_CLASSIFIER_MODEL=your-vision-model-id
REFERENCE_CLASSIFIER_BASE_URL=https://your-provider.example/v1/chat/completions
REFERENCE_CLASSIFIER_API_KEY=your-secret
```

ModelScope remains available as an optional preset and v0.1.x compatibility path:

```text
REFERENCE_CLASSIFIER_PROVIDER=modelscope
REFERENCE_CLASSIFIER_MODEL=Qwen/Qwen3.5-397B-A17B
MODELSCOPE_TOKEN=your-token
```

If `provider=auto` is used, the server resolves configuration in this order:

1. Explicit tool arguments.
2. `REFERENCE_CLASSIFIER_*` environment variables.
3. Legacy `RC_PROVIDER` / `RC_MODEL_ID` / `OPENAI_COMPATIBLE_BASE_URL` / `OPENAI_API_KEY` variables.
4. Existing `MODELSCOPE_TOKEN` as a backward-compatible ModelScope fallback.

No API secret is returned by MCP tools or stored in policy output.

## MCP tools

- `inspect_theme_package` — inspect themes with **zero model/API calls**.
- `analyze_theme_package` — analyze reference images, freeze and cache a Policy Set.
- `classify_images` — classify explicit local image files with Policy-cache reuse.
- `classify_directory` — batch-classify a directory and export ranked results.
- `resume_classification` — continue a checkpoint without restarting completed work.

## Install

Install Core and MCP into the same Python 3.10+ environment:

```powershell
python -m pip install reference_classifier_core-0.3.0-py3-none-any.whl
python -m pip install reference_classifier_mcp-0.2.0-py3-none-any.whl
```

Then run the offline self-test:

```powershell
reference-classifier-mcp-selftest
```

The self-test does not access the network or call a model API.

## Generic MCP host configuration

```json
{
  "mcpServers": {
    "reference_classifier": {
      "command": "reference-classifier-mcp",
      "args": [],
      "env": {
        "REFERENCE_CLASSIFIER_PROVIDER": "openai-compatible",
        "REFERENCE_CLASSIFIER_MODEL": "your-vision-model-id",
        "REFERENCE_CLASSIFIER_BASE_URL": "https://your-provider.example/v1/chat/completions",
        "REFERENCE_CLASSIFIER_API_KEY": "YOUR_SECRET"
      }
    }
  }
}
```

The endpoint must accept OpenAI-style multimodal chat messages including image content and return a compatible chat-completions response shape.

## ModelScope preset

ModelScope is still supported, but is no longer a requirement:

```json
{
  "mcpServers": {
    "reference_classifier": {
      "command": "reference-classifier-mcp",
      "args": [],
      "env": {
        "REFERENCE_CLASSIFIER_PROVIDER": "modelscope",
        "REFERENCE_CLASSIFIER_MODEL": "Qwen/Qwen3.5-397B-A17B",
        "MODELSCOPE_TOKEN": "YOUR_TOKEN"
      }
    }
  }
}
```

## Policy cache and API calls

A typical efficient flow is:

```text
analyze_theme_package
        ↓
Frozen Policy Cache
        ↓
classify_images / classify_directory
        ↓
resume_classification (if interrupted)
```

The accounting layer reports API **call counts**, not provider-specific points, credits or money. This keeps the workflow portable across providers.

## Security

Keep API keys in the MCP host's secret/environment configuration. Do not commit `.env`, API keys, private theme packages, checkpoints, or personal image datasets to a public repository.
