from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Any


@dataclass
class CachedPolicy:
    key: str
    theme_signature: str
    provider: str
    model_id: str
    policy_set: dict[str, Any]


class PolicyCache:
    def __init__(self) -> None:
        self._lock = RLock()
        self._items: dict[str, CachedPolicy] = {}

    @staticmethod
    def make_key(*, theme_signature: str, provider: str, model_id: str) -> str:
        return f"{provider}:{model_id}:{theme_signature}"

    def get(self, key: str) -> CachedPolicy | None:
        with self._lock:
            return self._items.get(key)

    def put(self, item: CachedPolicy) -> None:
        with self._lock:
            self._items[item.key] = item

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


POLICY_CACHE = PolicyCache()
