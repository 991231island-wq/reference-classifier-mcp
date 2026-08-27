from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .exceptions import ReferenceClassifierError

CHECKPOINT_SCHEMA_VERSION = "reference-classifier-checkpoint-v1"


class CheckpointError(ReferenceClassifierError):
    """Raised when checkpoint state cannot be used safely."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def checkpoint_path(output_dir: str | Path) -> Path:
    return Path(output_dir).expanduser().resolve() / ".reference-classifier" / "checkpoint.json"


def save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(state)
    payload["schema_version"] = CHECKPOINT_SCHEMA_VERSION
    payload["updated_at"] = utc_now()
    if not payload.get("created_at"):
        payload["created_at"] = payload["updated_at"]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_checkpoint(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise CheckpointError(f"没有找到断点文件：{path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CheckpointError("断点文件无法解析。") from exc
    if not isinstance(data, dict) or data.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise CheckpointError("断点版本不兼容。")
    return data


def validate_checkpoint(
    state: dict[str, Any],
    *,
    theme_package_signature: str,
    input_signature: str,
    model_id: str,
    batch_size: int,
) -> None:
    checks = {
        "theme_package_signature": theme_package_signature,
        "input_signature": input_signature,
        "model_id": model_id,
    }
    for key, expected in checks.items():
        actual = str(state.get(key) or "")
        if actual != str(expected):
            raise CheckpointError(f"断点与当前任务不匹配：{key} 已变化。")
    saved_plan = state.get("batch_plan") or {}
    try:
        saved_batch = int(saved_plan.get("batch_size"))
    except Exception as exc:
        raise CheckpointError("断点缺少有效 batch_size。") from exc
    if saved_batch != int(batch_size):
        raise CheckpointError(
            f"断点 batch_size={saved_batch}，当前解析为 {batch_size}。恢复时必须保持相同批处理策略。"
        )
