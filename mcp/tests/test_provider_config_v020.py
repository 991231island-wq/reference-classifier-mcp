from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from reference_classifier_mcp.config import ProviderConfig, LEGACY_MODELSCOPE_MODEL_ID


class ProviderConfigV020Tests(unittest.TestCase):
    def test_auto_resolves_generic_openai_compatible_environment(self):
        env = {
            "REFERENCE_CLASSIFIER_PROVIDER": "openai-compatible",
            "REFERENCE_CLASSIFIER_MODEL": "acme/vision-model",
            "REFERENCE_CLASSIFIER_BASE_URL": "https://example.invalid/v1/chat/completions",
            "REFERENCE_CLASSIFIER_API_KEY": "secret",
        }
        with patch.dict(os.environ, env, clear=True):
            config = ProviderConfig()
            self.assertEqual(config.resolved_provider(), "openai-compatible")
            self.assertEqual(config.resolved_model_id(), "acme/vision-model")
            self.assertEqual(config.resolved_base_url(), env["REFERENCE_CLASSIFIER_BASE_URL"])
            key, name = config.resolved_api_key()
            self.assertEqual(key, "secret")
            self.assertEqual(name, "REFERENCE_CLASSIFIER_API_KEY")

    def test_auto_resolves_base_url_as_openai_compatible(self):
        env = {
            "REFERENCE_CLASSIFIER_MODEL": "local/vision",
            "REFERENCE_CLASSIFIER_BASE_URL": "http://127.0.0.1:8000/v1/chat/completions",
            "REFERENCE_CLASSIFIER_API_KEY": "local-key",
        }
        with patch.dict(os.environ, env, clear=True):
            config = ProviderConfig()
            self.assertEqual(config.resolved_provider(), "openai-compatible")
            self.assertEqual(config.resolved_model_id(), "local/vision")

    def test_modelscope_is_legacy_auto_fallback_not_global_default(self):
        with patch.dict(os.environ, {"MODELSCOPE_TOKEN": "token"}, clear=True):
            config = ProviderConfig()
            self.assertEqual(config.resolved_provider(), "modelscope")
            self.assertEqual(config.resolved_model_id(), LEGACY_MODELSCOPE_MODEL_ID)

    def test_unconfigured_auto_fails_with_actionable_message(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "尚未配置视觉模型 Provider"):
                ProviderConfig().resolved_provider()


if __name__ == "__main__":
    unittest.main()
