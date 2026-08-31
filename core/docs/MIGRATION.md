# Migration to Core v0.3.0

## What changed

Core is now explicitly provider-neutral. It no longer silently chooses a Qwen model when `model_id` is omitted.

### Before

```python
engine = ReferenceClassifier(provider)
```

### Now

```python
engine = ReferenceClassifier(provider, model_id="your-vision-model-id")
```

Or use the provider-neutral environment configuration:

```text
REFERENCE_CLASSIFIER_PROVIDER=openai-compatible
REFERENCE_CLASSIFIER_MODEL=your-vision-model-id
REFERENCE_CLASSIFIER_BASE_URL=https://your-provider.example/v1/chat/completions
REFERENCE_CLASSIFIER_API_KEY=your-secret
```

```python
from reference_classifier import ReferenceClassifier
from reference_classifier.providers import ProviderSettings, build_provider

provider, resolved = build_provider(ProviderSettings(provider="auto"))
engine = ReferenceClassifier(provider, model_id=resolved.model_id)
```

## Existing ModelScope users

Existing deployments can continue to use:

```text
MODELSCOPE_TOKEN=...
```

and explicitly select `provider=modelscope`. Auto mode also recognizes an existing ModelScope token as a compatibility fallback. ModelScope is no longer required for new users.
