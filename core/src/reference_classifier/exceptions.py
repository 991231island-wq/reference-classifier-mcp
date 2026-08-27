from __future__ import annotations

from typing import Any


class ReferenceClassifierError(RuntimeError):
    """Base error for the reference-guided classifier."""


class PolicyError(ReferenceClassifierError):
    """Raised when reference-policy generation or validation fails."""


class ScoringError(ReferenceClassifierError):
    """Raised when multi-theme scoring fails."""


class ProviderError(ReferenceClassifierError):
    """Raised when an LLM/vision provider request fails."""


class ImageInputError(ReferenceClassifierError):
    """Raised when an image cannot be loaded or normalized."""


class ResponseStructureError(PolicyError):
    """Model/API response exists, but its answer payload cannot be located.

    ``response_data`` is intentionally kept on the exception so higher-level
    runners can persist a diagnostic JSON file without changing provider APIs.
    """

    def __init__(self, message: str, *, response_data: Any = None) -> None:
        super().__init__(message)
        self.response_data = response_data


class ScoringResponseError(ScoringError):
    """A score response was received but remained unusable after repair."""

    def __init__(
        self,
        message: str,
        *,
        response_data: Any = None,
        response_text: str = "",
        repair_response_data: Any = None,
        repair_response_text: str = "",
    ) -> None:
        super().__init__(message)
        self.response_data = response_data
        self.response_text = response_text
        self.repair_response_data = repair_response_data
        self.repair_response_text = repair_response_text
