from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from reference_classifier import ReferenceClassifier
from reference_classifier.providers import ModelScopeProvider, OpenAICompatibleProvider

ProviderName = Literal["auto", "modelscope", "openai-compatible"]
LEGACY_MODELSCOPE_MODEL_ID = "Qwen/Qwen3.5-397B-A17B"


def _env(*names: str) -> str:
    for name in names:
        value = str(os.environ.get(name, "") or "").strip()
        if value:
            return value
    return ""


@dataclass(frozen=True)
class ProviderConfig:
    """Provider-neutral runtime configuration.

    New users should prefer REFERENCE_CLASSIFIER_* environment variables.
    Legacy ModelScope/OpenAI-compatible variables remain supported so v0.1.x
    installations can upgrade without changing their secret setup.
    """

    provider: ProviderName = "auto"
    model_id: str = ""
    base_url: str = ""
    api_key_env: str = ""
    timeout: int = 120
    max_attempts: int = 2

    def resolved_provider(self) -> Literal["modelscope", "openai-compatible"]:
        explicit = str(self.provider or "auto").strip().casefold()
        if explicit not in {"auto", "modelscope", "openai-compatible"}:
            raise ValueError("provider 必须是 auto / modelscope / openai-compatible。")
        if explicit != "auto":
            return explicit  # type: ignore[return-value]

        env_provider = _env("REFERENCE_CLASSIFIER_PROVIDER", "RC_PROVIDER").casefold()
        if env_provider:
            if env_provider not in {"modelscope", "openai-compatible"}:
                raise ValueError(
                    "REFERENCE_CLASSIFIER_PROVIDER 必须是 modelscope 或 openai-compatible。"
                )
            return env_provider  # type: ignore[return-value]

        # Generic BYOM configuration wins when a custom endpoint is present.
        if self.resolved_base_url():
            return "openai-compatible"

        # Backward compatibility: an existing ModelScope token can still make
        # auto mode work without forcing new configuration on old users.
        if _env("MODELSCOPE_TOKEN"):
            return "modelscope"

        raise ValueError(
            "尚未配置视觉模型 Provider。请设置 REFERENCE_CLASSIFIER_PROVIDER、"
            "REFERENCE_CLASSIFIER_MODEL，并为 openai-compatible 提供 "
            "REFERENCE_CLASSIFIER_BASE_URL / REFERENCE_CLASSIFIER_API_KEY；"
            "或显式选择 modelscope 并配置 MODELSCOPE_TOKEN。"
        )

    def resolved_model_id(self, provider: str | None = None) -> str:
        selected = provider or self.resolved_provider()
        model_id = str(self.model_id or "").strip() or _env(
            "REFERENCE_CLASSIFIER_MODEL", "RC_MODEL_ID"
        )
        if model_id:
            return model_id
        if selected == "modelscope":
            # Legacy fallback only. ModelScope is no longer the generic default.
            return _env("MODELSCOPE_MODEL_ID") or LEGACY_MODELSCOPE_MODEL_ID
        raise ValueError(
            "缺少视觉模型 ID。请设置 REFERENCE_CLASSIFIER_MODEL，"
            "或在工具调用中传入 model_id。"
        )

    def normalized_model_id(self) -> str:
        return self.resolved_model_id()

    def resolved_base_url(self) -> str:
        return str(self.base_url or "").strip() or _env(
            "REFERENCE_CLASSIFIER_BASE_URL", "OPENAI_COMPATIBLE_BASE_URL"
        )

    def resolved_api_key(self, provider: str | None = None) -> tuple[str, str]:
        selected = provider or self.resolved_provider()
        if self.api_key_env:
            env_name = str(self.api_key_env).strip()
            value = _env(env_name)
            if not value:
                raise ValueError(f"缺少 API Key。请在 MCP Server 环境中设置 {env_name}。")
            return value, env_name

        generic = _env("REFERENCE_CLASSIFIER_API_KEY")
        if generic:
            return generic, "REFERENCE_CLASSIFIER_API_KEY"

        if selected == "modelscope":
            token = _env("MODELSCOPE_TOKEN")
            if not token:
                raise ValueError(
                    "缺少 ModelScope Token。请设置 REFERENCE_CLASSIFIER_API_KEY "
                    "或 MODELSCOPE_TOKEN。"
                )
            return token, "MODELSCOPE_TOKEN"

        api_key = _env("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "缺少 API Key。请设置 REFERENCE_CLASSIFIER_API_KEY、OPENAI_API_KEY，"
                "或通过 api_key_env 指定其他环境变量。"
            )
        return api_key, "OPENAI_API_KEY"

    def cache_namespace(self) -> str:
        try:
            selected = self.resolved_provider()
        except ValueError:
            # Useful for offline/static tests where build_engine is replaced by a fake.
            # Real execution resolves/validates the Provider before a model call.
            return "auto:unconfigured"
        if selected == "modelscope":
            return "modelscope"
        return f"openai-compatible:{self.resolved_base_url()}"


def build_engine(config: ProviderConfig) -> ReferenceClassifier:
    provider_name = config.resolved_provider()
    model_id = config.resolved_model_id(provider_name)
    api_key, _env_name = config.resolved_api_key(provider_name)

    if provider_name == "modelscope":
        provider = ModelScopeProvider(
            token=api_key,
            timeout=config.timeout,
            max_attempts=config.max_attempts,
        )
        return ReferenceClassifier(provider, model_id=model_id)

    base_url = config.resolved_base_url()
    if not base_url.startswith(("http://", "https://")):
        raise ValueError(
            "openai-compatible Provider 必须提供完整的 chat/completions URL。"
            "请设置 REFERENCE_CLASSIFIER_BASE_URL 或传入 base_url。"
        )
    provider = OpenAICompatibleProvider(
        api_key=api_key,
        base_url=base_url,
        timeout=config.timeout,
        max_attempts=config.max_attempts,
    )
    return ReferenceClassifier(provider, model_id=model_id)
