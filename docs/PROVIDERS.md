# Provider Configuration

Reference Classifier v0.2.0+ is provider-agnostic.

## Recommended: OpenAI-compatible multimodal API

Environment variables:

```text
REFERENCE_CLASSIFIER_PROVIDER=openai-compatible
REFERENCE_CLASSIFIER_MODEL=your-vision-model-id
REFERENCE_CLASSIFIER_BASE_URL=https://your-provider.example/v1/chat/completions
REFERENCE_CLASSIFIER_API_KEY=YOUR_SECRET
```

The provider should accept multimodal Chat Completions requests containing text and image input.

## MCP configuration example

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

## ModelScope compatibility

```text
REFERENCE_CLASSIFIER_PROVIDER=modelscope
REFERENCE_CLASSIFIER_MODEL=Qwen/Qwen3.5-397B-A17B
MODELSCOPE_TOKEN=YOUR_TOKEN
```

ModelScope is supported for compatibility but is not the required/default platform.

## Auto resolution

MCP tools may use `provider=auto`.

Resolution priority:

1. Explicit tool-call provider/model arguments
2. `REFERENCE_CLASSIFIER_*`
3. compatible legacy environment variables
4. ModelScope compatibility fallback when `MODELSCOPE_TOKEN` is present

If no usable provider is configured, the MCP server should return an explicit configuration error.
