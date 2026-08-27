from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .exceptions import ScoringError

MAX_BATCH_SIZE = 8


@dataclass(frozen=True)
class ModelBatchProfile:
    """Conservative, library-owned batching guidance.

    These values are NOT provider/model hard limits. They are safe defaults for
    Contact-Sheet based visual classification and may be overridden by callers.
    """

    profile_id: str
    recommended_batch_size: int = 4
    max_recommended_batch_size: int = 8
    contact_cell_px: int = 640
    note: str = "通用保守配置"


_MODEL_PROFILES: tuple[tuple[str, ModelBatchProfile], ...] = (
    (
        "qwen3.5-397b",
        ModelBatchProfile(
            profile_id="qwen3.5-397b",
            recommended_batch_size=4,
            max_recommended_batch_size=8,
            contact_cell_px=680,
            note="大模型保守配置；细粒度主题仍建议 2~4 张/批",
        ),
    ),
    (
        "qwen3.5-35b",
        ModelBatchProfile(
            profile_id="qwen3.5-35b",
            recommended_batch_size=4,
            max_recommended_batch_size=6,
            contact_cell_px=660,
            note="轻量模型保守配置",
        ),
    ),
    (
        "qwen2.5-vl-72b",
        ModelBatchProfile(
            profile_id="qwen2.5-vl-72b",
            recommended_batch_size=4,
            max_recommended_batch_size=6,
            contact_cell_px=660,
            note="视觉模型保守配置",
        ),
    ),
    (
        "qwen2.5-vl-32b",
        ModelBatchProfile(
            profile_id="qwen2.5-vl-32b",
            recommended_batch_size=2,
            max_recommended_batch_size=4,
            contact_cell_px=700,
            note="轻量视觉模型保守配置",
        ),
    ),
)

_DEFAULT_PROFILE = ModelBatchProfile(
    profile_id="generic",
    recommended_batch_size=4,
    max_recommended_batch_size=4,
    contact_cell_px=660,
    note="未知模型使用保守默认值；可通过 --batch-size 手动覆盖",
)


def model_batch_profile(model_id: str) -> ModelBatchProfile:
    key = str(model_id or "").casefold()
    for needle, profile in _MODEL_PROFILES:
        if needle in key:
            return profile
    return _DEFAULT_PROFILE


def _parse_requested_batch_size(value: str | int) -> int | None:
    if isinstance(value, int):
        number = value
    else:
        text = str(value or "auto").strip().casefold()
        if text == "auto":
            return None
        try:
            number = int(text)
        except ValueError as exc:
            raise ScoringError("batch_size 必须为 auto 或 1~8 的整数。") from exc
    if not 1 <= number <= MAX_BATCH_SIZE:
        raise ScoringError(f"batch_size 必须在 1~{MAX_BATCH_SIZE} 之间。")
    return number


def resolve_batch_plan(
    *,
    model_id: str,
    theme_count: int,
    requested: str | int = "auto",
    detail: str = "auto",
) -> dict[str, Any]:
    """Resolve a fixed batch size for one run.

    `auto` is deliberately conservative. It uses model profile + theme count +
    requested visual detail, but never claims to represent an official model limit.
    """

    if theme_count < 1:
        raise ScoringError("theme_count 必须至少为 1。")
    detail_value = str(detail or "auto").strip().casefold()
    if detail_value not in {"auto", "fine", "normal", "coarse"}:
        raise ScoringError("detail 必须是 auto / fine / normal / coarse。")

    profile = model_batch_profile(model_id)
    manual = _parse_requested_batch_size(requested)
    warnings: list[str] = []

    if manual is not None:
        selected = manual
        if manual > profile.max_recommended_batch_size:
            warnings.append(
                f"手动 batch_size={manual} 高于当前模型的库内保守推荐上限 "
                f"{profile.max_recommended_batch_size}；这不是官方硬限制，但可能降低细节辨识稳定性。"
            )
        reason = "用户手动指定"
    else:
        selected = profile.recommended_batch_size
        reasons = [f"模型配置 {profile.profile_id} 推荐 {profile.recommended_batch_size} 张/批"]

        if theme_count >= 7:
            selected = min(selected, 2)
            reasons.append("主题达到 7~8 个，降低单批复杂度")
        elif theme_count >= 5:
            selected = min(selected, 4)
            reasons.append("主题达到 5~6 个，保持保守批量")

        if detail_value == "fine":
            selected = min(selected, 2)
            reasons.append("fine 细粒度模式优先保留单图视觉细节")
        elif detail_value == "normal":
            selected = min(selected, 4)
            reasons.append("normal 模式最多采用 4 张/批")
        elif detail_value == "coarse":
            if theme_count <= 4:
                selected = min(profile.max_recommended_batch_size, max(selected, 6))
                reasons.append("coarse 模式且主题不超过 4 个，可适度提高批量以减少 API 调用")
            else:
                reasons.append("coarse 模式，但主题较多，仍保持保守批量")

        selected = max(1, min(MAX_BATCH_SIZE, selected))
        reason = "；".join(reasons)

    # Contact-sheet cells shrink slightly for larger batches so encoded images do
    # not grow without bound, while remaining large enough for visual inspection.
    cell_px = profile.contact_cell_px
    if selected >= 7:
        cell_px = min(cell_px, 600)
    elif selected >= 5:
        cell_px = min(cell_px, 640)
    elif selected <= 2:
        cell_px = max(cell_px, 720)

    return {
        "mode": "manual" if manual is not None else "auto",
        "batch_size": selected,
        "detail": detail_value,
        "profile": asdict(profile),
        "contact_cell_px": cell_px,
        "reason": reason,
        "warnings": warnings,
        "note": "ModelBatchProfile 是本库的经验性保守策略，不代表模型厂商官方容量或限制。",
    }


def contact_sheet_grid(image_count: int) -> tuple[int, int]:
    if not 1 <= image_count <= MAX_BATCH_SIZE:
        raise ScoringError(f"Contact Sheet 图片数量必须为 1~{MAX_BATCH_SIZE}。")
    if image_count == 1:
        cols = 1
    elif image_count <= 4:
        cols = 2
    elif image_count <= 6:
        cols = 3
    else:
        cols = 4
    rows = (image_count + cols - 1) // cols
    return cols, rows
