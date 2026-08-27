from __future__ import annotations

import re
import time
from typing import Any

import requests

from ..exceptions import ProviderError
from .base import VisionProvider


class OpenAICompatibleProvider(VisionProvider):
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        timeout: int = 90,
        max_attempts: int = 2,
        headers: dict[str, str] | None = None,
        default_payload: dict[str, Any] | None = None,
    ) -> None:
        self.api_key = str(api_key or "").strip()
        self.base_url = str(base_url or "").strip()
        self.timeout = int(timeout)
        self.max_attempts = int(max_attempts)
        self.headers = dict(headers or {})
        self.default_payload = dict(default_payload or {})
        self._api_request_attempts = 0
        self._api_successful_responses = 0
        self._api_failed_attempts = 0
        self._api_retry_attempts = 0
        if not self.api_key:
            raise ProviderError("api_key 不能为空。")
        if not self.base_url.startswith(("http://", "https://")):
            raise ProviderError("base_url 必须是完整的 HTTP(S) 地址。")

    def get_api_call_stats(self) -> dict[str, int]:
        return {
            "request_attempts": int(self._api_request_attempts),
            "successful_responses": int(self._api_successful_responses),
            "failed_attempts": int(self._api_failed_attempts),
            "retry_attempts": int(self._api_retry_attempts),
        }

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
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
            **self.default_payload,
            **self.model_options(model_id),
            **(extra_payload or {}),
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            **self.headers,
        }
        last_error = "未知错误"
        for attempt in range(1, self.max_attempts + 1):
            self._api_request_attempts += 1
            if attempt > 1:
                self._api_retry_attempts += 1
            attempt_succeeded = False
            try:
                response = requests.post(self.base_url, headers=headers, json=payload, timeout=self.timeout)
                body = response.text or ""
                if response.status_code == 401:
                    raise ProviderError("API 凭证无效或已过期。")
                if response.status_code == 403:
                    raise ProviderError("当前凭证没有模型调用权限。")
                if response.status_code in (400, 404):
                    detail = re.sub(r"\s+", " ", body).strip()[:800]
                    raise ProviderError(
                        f"Provider 无法处理请求（HTTP {response.status_code}）"
                        + (f"：{detail}" if detail else "")
                    )
                if response.ok:
                    try:
                        data = response.json()
                    except ValueError as exc:
                        raise ProviderError("Provider 返回了非 JSON API 响应。") from exc
                    attempt_succeeded = True
                    self._api_successful_responses += 1
                    return data
                detail = re.sub(r"\s+", " ", body).strip()[:800]
                last_error = f"HTTP {response.status_code}" + (f"：{detail}" if detail else "")
            except ProviderError:
                raise
            except requests.Timeout:
                last_error = f"请求超过 {self.timeout} 秒仍未响应"
            except requests.ConnectionError as exc:
                last_error = f"网络连接失败：{type(exc).__name__}"
            except requests.RequestException as exc:
                last_error = f"请求异常：{type(exc).__name__}: {exc}"
            finally:
                if not attempt_succeeded:
                    self._api_failed_attempts += 1
            if attempt < self.max_attempts:
                time.sleep(2)
        raise ProviderError(f"Provider 连续 {self.max_attempts} 次没有成功响应。最后错误：{last_error}")
