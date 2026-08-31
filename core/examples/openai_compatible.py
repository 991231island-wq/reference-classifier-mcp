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

print("Reference Classifier is ready with your OpenAI-compatible vision model:", engine.model_id)
