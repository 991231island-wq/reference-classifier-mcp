# Reference Classifier Core v0.3.0

Provider-neutral engine for **reference-guided visual classification**.

Reference Classifier converts reference images plus optional theme guidance into frozen classification policies, then scores and uniquely assigns dataset images to the closest theme. It also provides ranked exports, adaptive batching, checkpoint/resume and API-call accounting.

## v0.3.0: Bring Your Own Vision Model

Core no longer assumes a global default model. Callers must provide a vision-capable model ID and a provider.

Two provider paths are included:

- `OpenAICompatibleProvider` — generic path for endpoints exposing compatible multimodal `chat/completions` behavior.
- `ModelScopeProvider` — optional preset retained for existing ModelScope/Qwen users.

The classification algorithm itself is independent from either provider.

## Direct Python usage

### Generic OpenAI-compatible endpoint

```python
import os
from reference_classifier import ReferenceClassifier
from reference_classifier.providers import OpenAICompatibleProvider

provider = OpenAICompatibleProvider(
    api_key=os.environ["REFERENCE_CLASSIFIER_API_KEY"],
    base_url=os.environ["REFERENCE_CLASSIFIER_BASE_URL"],
)

engine = ReferenceClassifier(
    provider,
    model_id=os.environ["REFERENCE_CLASSIFIER_MODEL"],
)
```

### Provider factory / auto configuration

```python
from reference_classifier import ReferenceClassifier
from reference_classifier.providers import ProviderSettings, build_provider

provider, resolved = build_provider(ProviderSettings(provider="auto"))
engine = ReferenceClassifier(provider, model_id=resolved.model_id)
```

Recommended environment variables:

```text
REFERENCE_CLASSIFIER_PROVIDER=openai-compatible
REFERENCE_CLASSIFIER_MODEL=your-vision-model-id
REFERENCE_CLASSIFIER_BASE_URL=https://your-provider.example/v1/chat/completions
REFERENCE_CLASSIFIER_API_KEY=your-secret
```

### Optional ModelScope preset

```python
import os
from reference_classifier import ReferenceClassifier
from reference_classifier.providers import ModelScopeProvider

provider = ModelScopeProvider(token=os.environ["MODELSCOPE_TOKEN"])
engine = ReferenceClassifier(provider, model_id="Qwen/Qwen3.5-397B-A17B")
```

ModelScope is supported, but is not required.

## CLI

```powershell
reference-classifier-run `
  --theme-package album-theme.zip `
  --input .\photos `
  --output .\output `
  --provider auto
```

`provider=auto` resolves `REFERENCE_CLASSIFIER_*` variables. You can also pass `--provider`, `--model`, `--base-url`, and `--api-key-env` explicitly.

## Core behavior

- Portable `.album-theme.zip` theme packages
- Frozen Policy Set
- Multi-theme scoring and unique assignment
- Stable per-theme ranking
- 1–8 image contact-sheet batching
- Adaptive split fallback
- Checkpoint/resume
- Partial/final exports
- Provider retry accounting
- API-call accounting by purpose

## Compatibility note

v0.2.x code that explicitly constructed `ReferenceClassifier(..., model_id="...")` keeps working.

The intentional breaking change is that `ReferenceClassifier(provider)` without a model ID now raises a clear error instead of silently selecting Qwen.
