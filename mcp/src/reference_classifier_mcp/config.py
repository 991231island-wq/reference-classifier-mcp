from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from reference_classifier import DEFAULT_MODEL_ID, ReferenceClassifier
from reference_classifier.providers import ModelScopeProvider, OpenAICompatibleProvider

ProviderName = Literal["modelscope", "openai-compatible"]


@dataclass(frozen=True)
class ProviderConfig:
    provider: ProviderName = "modelscope"
    model_id: str = DEFAULT_MODEL_ID
    base_url: str = ""
    api_key_env: str = ""
    timeout: int = 120
    max_attempts: int = 2

    def normalized_model_id(self) -> str:
        return str(self.model_id or os.environ.get("RC_MODEL_ID") or DEFAULT_MODEL_ID).strip()


def build_engine(config: ProviderConfig) -> ReferenceClassifier:
    model_id = config.normalized_model_id()
    if config.provider == "modelscope":
        env_name = config.api_key_env or "MODELSCOPE_TOKEN"
        token = str(os.environ.get(env_name, "")).strip()
        if not token:
            raise ValueError(f"缺少 ModelScope Token。请在 MCP Server 环境中设置 {env_name}。")
        provider = ModelScopeProvider(token=token, timeout=config.timeout, max_attempts=config.max_attempts)
        return ReferenceClassifier(provider, model_id=model_id)

    env_name = config.api_key_env or "OPENAI_API_KEY"
    api_key = str(os.environ.get(env_name, "")).strip()
    if not api_key:
        raise ValueError(f"缺少 API Key。请在 MCP Server 环境中设置 {env_name}。")
    base_url = str(config.base_url or os.environ.get("OPENAI_COMPATIBLE_BASE_URL") or "").strip()
    if not base_url.startswith(("http://", "https://")):
        raise ValueError("openai-compatible Provider 必须提供完整的 chat/completions base_url。")
    provider = OpenAICompatibleProvider(
        api_key=api_key,
        base_url=base_url,
        timeout=config.timeout,
        max_attempts=config.max_attempts,
    )
    return ReferenceClassifier(provider, model_id=model_id)
