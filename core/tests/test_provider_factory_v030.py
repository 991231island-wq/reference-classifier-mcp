from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from reference_classifier import ReferenceClassifier
from reference_classifier.exceptions import PolicyError
from reference_classifier.providers.base import VisionProvider
from reference_classifier.providers.factory import ProviderSettings, LEGACY_MODELSCOPE_MODEL_ID


class DummyProvider(VisionProvider):
    def chat(self, **kwargs):
        return {}


class ProviderFactoryV030Tests(unittest.TestCase):
    def test_reference_classifier_requires_explicit_model(self):
        with self.assertRaisesRegex(PolicyError, "model_id"):
            ReferenceClassifier(DummyProvider())

    def test_generic_environment_resolves_openai_compatible(self):
        env = {
            "REFERENCE_CLASSIFIER_PROVIDER": "openai-compatible",
            "REFERENCE_CLASSIFIER_MODEL": "acme/vision",
            "REFERENCE_CLASSIFIER_BASE_URL": "https://example.invalid/v1/chat/completions",
            "REFERENCE_CLASSIFIER_API_KEY": "secret",
        }
        with patch.dict(os.environ, env, clear=True):
            resolved = ProviderSettings().resolve()
            self.assertEqual(resolved.provider, "openai-compatible")
            self.assertEqual(resolved.model_id, "acme/vision")
            self.assertEqual(resolved.api_key_env, "REFERENCE_CLASSIFIER_API_KEY")

    def test_modelscope_compatibility_fallback(self):
        with patch.dict(os.environ, {"MODELSCOPE_TOKEN": "token"}, clear=True):
            resolved = ProviderSettings().resolve()
            self.assertEqual(resolved.provider, "modelscope")
            self.assertEqual(resolved.model_id, LEGACY_MODELSCOPE_MODEL_ID)


if __name__ == "__main__":
    unittest.main()
