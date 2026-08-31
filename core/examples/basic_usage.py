from reference_classifier import ReferenceClassifier
from reference_classifier.providers import ProviderSettings, build_provider

# Recommended: configure REFERENCE_CLASSIFIER_PROVIDER / MODEL / BASE_URL / API_KEY
# in the environment, then let the factory resolve the provider.
provider, resolved = build_provider(ProviderSettings(provider="auto"))
engine = ReferenceClassifier(provider, model_id=resolved.model_id)

print("provider:", resolved.provider)
print("model:", engine.model_id)
