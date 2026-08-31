from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from .modelscope import ModelScopeProvider
from .openai_compatible import OpenAICompatibleProvider

ProviderName = Literal["auto", "modelscope", "openai-compatible"]
LEGACY_MODELSCOPE_MODEL_ID = "Qwen/Qwen3.5-397B-A17B"


def _env(*names: str) -> str:
    for name in names:
        value = str(os.environ.get(name, "") or "").strip()
        if value:
            return value
    return ""


@dataclass(frozen=True)
class ResolvedProvider:
    provider: Literal["modelscope", "openai-compatible"]
    model_id: str
    base_url: str
    api_key_env: str


@dataclass(frozen=True)
class ProviderSettings:
    provider: ProviderName = "auto"
    model_id: str = ""
    base_url: str = ""
    api_key_env: str = ""
    timeout: int = 120
    max_attempts: int = 2

    def resolve(self) -> ResolvedProvider:
        explicit = str(self.provider or "auto").strip().casefold()
        if explicit not in {"auto", "modelscope", "openai-compatible"}:
            raise ValueError("provider 必须是 auto / modelscope / openai-compatible。")

        base_url = str(self.base_url or "").strip() or _env(
            "REFERENCE_CLASSIFIER_BASE_URL", "OPENAI_COMPATIBLE_BASE_URL"
        )
        if explicit == "auto":
            env_provider = _env("REFERENCE_CLASSIFIER_PROVIDER", "RC_PROVIDER").casefold()
            if env_provider:
                if env_provider not in {"modelscope", "openai-compatible"}:
                    raise ValueError("REFERENCE_CLASSIFIER_PROVIDER 必须是 modelscope 或 openai-compatible。")
                provider = env_provider
            elif base_url:
                provider = "openai-compatible"
            elif _env("MODELSCOPE_TOKEN"):
                provider = "modelscope"
            else:
                raise ValueError(
                    "尚未配置视觉模型 Provider。推荐设置 REFERENCE_CLASSIFIER_PROVIDER、"
                    "REFERENCE_CLASSIFIER_MODEL、REFERENCE_CLASSIFIER_API_KEY；"
                    "openai-compatible 还需要 REFERENCE_CLASSIFIER_BASE_URL。"
                )
        else:
            provider = explicit

        model_id = str(self.model_id or "").strip() or _env(
            "REFERENCE_CLASSIFIER_MODEL", "RC_MODEL_ID"
        )
        if not model_id and provider == "modelscope":
            model_id = _env("MODELSCOPE_MODEL_ID") or LEGACY_MODELSCOPE_MODEL_ID
        if not model_id:
            raise ValueError("缺少视觉模型 ID。请设置 REFERENCE_CLASSIFIER_MODEL 或传入 model_id。")

        if self.api_key_env:
            env_name = str(self.api_key_env).strip()
        elif _env("REFERENCE_CLASSIFIER_API_KEY"):
            env_name = "REFERENCE_CLASSIFIER_API_KEY"
        elif provider == "modelscope":
            env_name = "MODELSCOPE_TOKEN"
        else:
            env_name = "OPENAI_API_KEY"

        return ResolvedProvider(
            provider=provider,  # type: ignore[arg-type]
            model_id=model_id,
            base_url=base_url,
            api_key_env=env_name,
        )


def build_provider(settings: ProviderSettings):
    resolved = settings.resolve()
    api_key = str(os.environ.get(resolved.api_key_env, "") or "").strip()
    if not api_key:
        raise ValueError(f"缺少 API Key。请设置环境变量 {resolved.api_key_env}。")

    if resolved.provider == "modelscope":
        return ModelScopeProvider(
            token=api_key,
            timeout=settings.timeout,
            max_attempts=settings.max_attempts,
        ), resolved

    if not resolved.base_url.startswith(("http://", "https://")):
        raise ValueError(
            "openai-compatible Provider 必须提供完整的 chat/completions URL。"
            "请设置 REFERENCE_CLASSIFIER_BASE_URL 或传入 base_url。"
        )
    return OpenAICompatibleProvider(
        api_key=api_key,
        base_url=resolved.base_url,
        timeout=settings.timeout,
        max_attempts=settings.max_attempts,
    ), resolved
