from reference_classifier import ReferenceClassifier
from reference_classifier.providers import OpenAICompatibleProvider

provider = OpenAICompatibleProvider(
    api_key="YOUR_KEY",
    base_url="https://your-provider.example/v1/chat/completions",
)
engine = ReferenceClassifier(provider, model_id="YOUR_VISION_MODEL")

print(engine)
