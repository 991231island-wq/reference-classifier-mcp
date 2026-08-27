from __future__ import annotations

from typing import Any

from .openai_compatible import OpenAICompatibleProvider

MODELSCOPE_CHAT_COMPLETIONS_URL = "https://api-inference.modelscope.cn/v1/chat/completions"


class ModelScopeProvider(OpenAICompatibleProvider):
    """ModelScope API-Inference provider using a bearer token.

    The token can come from OAuth, an environment variable, a CLI secret store,
    or any other caller-owned credential flow. The core package does not manage OAuth.
    """

    def __init__(self, *, token: str, timeout: int = 90, max_attempts: int = 2) -> None:
        super().__init__(
            api_key=token,
            base_url=MODELSCOPE_CHAT_COMPLETIONS_URL,
            timeout=timeout,
            max_attempts=max_attempts,
        )

    def model_options(self, model_id: str) -> dict[str, Any]:
        if "qwen3.5" not in str(model_id or "").casefold():
            return {}
        return {
            "chat_template_kwargs": {"enable_thinking": False},
            "top_k": 20,
        }
