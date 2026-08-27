from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class VisionProvider(ABC):
    """Minimal provider contract used by ReferenceClassifier.

    Providers may optionally expose request accounting through
    :meth:`get_api_call_stats`. The core treats one outbound provider request
    attempt as one API call. Implementations that do not expose accounting are
    still supported; the engine then falls back to logical-call accounting.
    """

    @abstractmethod
    def chat(
        self,
        *,
        model_id: str,
        messages: list[dict],
        temperature: float = 0,
        max_tokens: int = 1200,
        stream: bool = False,
        extra_payload: dict[str, Any] | None = None,
    ) -> dict:
        raise NotImplementedError

    def model_options(self, model_id: str) -> dict[str, Any]:
        return {}

    def get_api_call_stats(self) -> dict[str, int]:
        """Return cumulative provider request-attempt counters when available."""
        return {
            "request_attempts": 0,
            "successful_responses": 0,
            "failed_attempts": 0,
            "retry_attempts": 0,
        }
