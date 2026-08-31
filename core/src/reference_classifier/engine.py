from __future__ import annotations

from pathlib import Path
from typing import Any

from .batching import MAX_BATCH_SIZE
from .exceptions import PolicyError, ResponseStructureError, ScoringError, ScoringResponseError
from .images import ImageSource, image_to_data_url, make_contact_sheet, reference_metadata
from .policy import DEFAULT_MODEL_ID, build_policy_prompt, freeze_policy_set, normalize_policy
from .providers.base import VisionProvider
from .ranking import attach_theme_names, rank_by_theme
from .response import extract_json_object, extract_message_text
from .scoring import build_scoring_prompt, extract_batch_scores, finalize_results, validate_frozen_policy_set
from .utils import canonical_json, fingerprint


class ReferenceClassifier:
    """High-level reference-guided visual classification engine.

    This class owns orchestration only. Authentication, OAuth, UI state, storage,
    and scheduling deliberately stay outside the core package.
    """

    def __init__(
        self,
        provider: VisionProvider,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        reference_max_tokens: int = 1800,
        scoring_max_tokens: int = 1200,
    ) -> None:
        self.provider = provider
        self.model_id = str(model_id or DEFAULT_MODEL_ID).strip()
        if not self.model_id:
            raise PolicyError("model_id 不能为空。Reference Classifier Core v0.3+ 不再绑定默认模型，请显式提供视觉模型 ID。")
        self.reference_max_tokens = int(reference_max_tokens)
        self.scoring_max_tokens = int(scoring_max_tokens)
        self._logical_calls: dict[str, int] = {}
        self._actual_api_calls: dict[str, int] = {}

    @staticmethod
    def _provider_stats(provider: VisionProvider) -> dict[str, int]:
        try:
            raw = provider.get_api_call_stats()
        except Exception:
            raw = {}
        return {
            "request_attempts": int(raw.get("request_attempts") or 0),
            "successful_responses": int(raw.get("successful_responses") or 0),
            "failed_attempts": int(raw.get("failed_attempts") or 0),
            "retry_attempts": int(raw.get("retry_attempts") or 0),
        }

    def _chat(self, purpose: str, **kwargs: Any) -> dict:
        purpose = str(purpose or "other").strip() or "other"
        self._logical_calls[purpose] = self._logical_calls.get(purpose, 0) + 1
        before = self._provider_stats(self.provider)
        try:
            return self.provider.chat(**kwargs)
        finally:
            after = self._provider_stats(self.provider)
            delta = max(0, after["request_attempts"] - before["request_attempts"])
            # Providers that do not implement request-level accounting still
            # count as one logical outbound API call per provider.chat().
            if delta <= 0:
                delta = 1
            self._actual_api_calls[purpose] = self._actual_api_calls.get(purpose, 0) + delta

    def get_api_call_accounting(self) -> dict[str, Any]:
        purposes = sorted(set(self._logical_calls) | set(self._actual_api_calls))
        logical = {key: int(self._logical_calls.get(key, 0)) for key in purposes}
        actual = {key: int(self._actual_api_calls.get(key, 0)) for key in purposes}
        logical_total = sum(logical.values())
        actual_total = sum(actual.values())
        reference_calls = actual.get("reference_analysis", 0)
        classification_calls = actual.get("classification", 0)
        repair_calls = actual.get("reference_format_repair", 0) + actual.get("classification_format_repair", 0)
        return {
            "logical_model_calls": {**logical, "total": logical_total},
            "actual_api_calls": {**actual, "total": actual_total},
            "reference_analysis_calls": reference_calls,
            "classification_calls": classification_calls,
            "format_repair_calls": repair_calls,
            "provider_retry_calls": max(0, actual_total - logical_total),
        }

    def reset_api_call_accounting(self) -> None:
        self._logical_calls.clear()
        self._actual_api_calls.clear()

    def _repair_policy_json(self, raw_text: str) -> dict:
        prompt = (
            "把下面的 Reference Policy 内容整理成严格 JSON。不要扩写，不要 Markdown，不要解释。\n"
            "必须保留并输出这些字段：analysis_direction、reference_summary、primary_goal、core_features、positive_rules、negative_rules。\n"
            "core_features 必须是 3~6 项，每项包含 name、description、weight、positive_signals、negative_signals。\n\n"
            "原始内容：\n" + str(raw_text or "")[:8000]
        )
        data = self._chat(
            "reference_format_repair",
            model_id=self.model_id,
            messages=[{"role": "user", "content": [{"type": "text", "text": prompt}]}],
            temperature=0,
            max_tokens=1400,
        )
        return extract_json_object(extract_message_text(data))

    def analyze_reference(
        self,
        *,
        theme_id: str,
        theme_name: str,
        reference_image: ImageSource,
        direction_prompt: str = "",
        reference_name: str | None = None,
    ) -> dict:
        if not str(theme_id or "").strip():
            raise PolicyError("缺少 theme_id。")
        if not str(theme_name or "").strip():
            raise PolicyError("请先填写主题名称。")
        image_url = image_to_data_url(reference_image)
        prompt = build_policy_prompt(theme_name, direction_prompt)
        data = self._chat(
            "reference_analysis",
            model_id=self.model_id,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": prompt},
                ],
            }],
            temperature=0,
            max_tokens=self.reference_max_tokens,
        )
        raw_text = extract_message_text(data)
        repaired = False
        try:
            raw_policy = extract_json_object(raw_text)
            policy = normalize_policy(raw_policy, theme_name=theme_name, direction_prompt=direction_prompt)
        except PolicyError:
            raw_policy = self._repair_policy_json(raw_text)
            policy = normalize_policy(raw_policy, theme_name=theme_name, direction_prompt=direction_prompt)
            repaired = True
        return {
            "theme_id": str(theme_id).strip(),
            "name": str(theme_name).strip(),
            "reference_image": reference_metadata(reference_image, name=reference_name),
            "direction_prompt": str(direction_prompt or "").strip(),
            "policy": policy,
            "policy_frozen": False,
            "policy_status": "ready",
            "policy_model_id": self.model_id,
            "policy_fingerprint": fingerprint({"theme_id": theme_id, "policy": policy}, prefix="draft"),
            "repaired": repaired,
            "model_response": raw_text,
        }

    def analyze_references(self, themes: list[dict], *, continue_on_error: bool = True) -> dict:
        """Analyze several references. A failed theme does not have to stop the rest."""
        successful: list[dict] = []
        failed: list[dict] = []
        for item in themes:
            try:
                successful.append(self.analyze_reference(
                    theme_id=item["theme_id"],
                    theme_name=item.get("name") or item.get("theme_name"),
                    reference_image=item["reference_image"],
                    direction_prompt=item.get("direction_prompt", ""),
                    reference_name=item.get("reference_name"),
                ))
            except Exception as exc:
                failed.append({
                    "theme_id": item.get("theme_id", ""),
                    "name": item.get("name") or item.get("theme_name") or "",
                    "error": str(exc),
                })
                if not continue_on_error:
                    raise
        return {"successful": successful, "failed": failed}

    def freeze(self, themes: list[dict]) -> dict:
        return freeze_policy_set(model_id=self.model_id, themes=themes)

    def _repair_score_json(self, raw_text: str, *, image_count: int, theme_ids: list[str]) -> tuple[str, dict]:
        expected = {
            str(index): {"theme_scores": {theme_id: 0 for theme_id in theme_ids}}
            for index in range(1, image_count + 1)
        }
        prompt = (
            "只修正下面评分结果的 JSON 格式，不要重新评分，不要改变任何已有数字。"
            "如果原始内容缺少某张图片或某个 theme_id 的分数，不要猜测或补造，直接保持缺失。"
            "不要解释，不要 Markdown。目标结构为：\n"
            + canonical_json(expected)
            + "\n\n原始返回：\n"
            + str(raw_text or "")[:8000]
        )
        data = self._chat(
            "classification_format_repair",
            model_id=self.model_id,
            messages=[{"role": "user", "content": [{"type": "text", "text": prompt}]}],
            temperature=0,
            max_tokens=900,
        )
        return extract_message_text(data), data

    def classify_batch(
        self,
        images: list[ImageSource],
        policy_set: dict,
        *,
        contact_cell_px: int = 660,
    ) -> list[dict]:
        if not 1 <= len(images) <= MAX_BATCH_SIZE:
            raise ScoringError(f"单批图片数量必须为 1~{MAX_BATCH_SIZE}。")
        validated = validate_frozen_policy_set(policy_set)
        if validated["model_id"] != self.model_id:
            raise ScoringError(
                f"当前 engine 模型 {self.model_id} 与 Frozen Policy Set 模型 {validated['model_id']} 不一致。"
            )
        sheet_url = make_contact_sheet(images, cell_width=int(contact_cell_px), cell_height=int(contact_cell_px))
        prompt = build_scoring_prompt(policy_set, len(images))
        score_pairs = len(images) * len(validated["theme_ids"])
        dynamic_max_tokens = max(self.scoring_max_tokens, min(3200, 500 + score_pairs * 28))
        data = self._chat(
            "classification",
            model_id=self.model_id,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": sheet_url}},
                    {"type": "text", "text": prompt},
                ],
            }],
            temperature=0,
            max_tokens=dynamic_max_tokens,
        )
        raw_text = extract_message_text(data)
        repaired_text = ""
        repair_data: dict | None = None
        try:
            parsed = extract_batch_scores(raw_text, image_count=len(images), theme_ids=validated["theme_ids"])
        except ScoringError as first_exc:
            try:
                repaired_text, repair_data = self._repair_score_json(
                    raw_text, image_count=len(images), theme_ids=validated["theme_ids"]
                )
                parsed = extract_batch_scores(
                    repaired_text, image_count=len(images), theme_ids=validated["theme_ids"]
                )
            except ResponseStructureError as repair_exc:
                raise ScoringResponseError(
                    f"评分 JSON 修复响应的数据结构无法识别：{repair_exc}",
                    response_data=data,
                    response_text=raw_text,
                    repair_response_data=getattr(repair_exc, "response_data", None),
                    repair_response_text="",
                ) from repair_exc
            except ScoringError as repair_exc:
                raise ScoringResponseError(
                    f"评分 JSON 在格式修复后仍无法使用：{repair_exc}",
                    response_data=data,
                    response_text=raw_text,
                    repair_response_data=repair_data,
                    repair_response_text=repaired_text,
                ) from repair_exc
            except PolicyError as repair_exc:
                raise ScoringResponseError(
                    f"评分 JSON 格式修复失败：{repair_exc}",
                    response_data=data,
                    response_text=raw_text,
                    repair_response_data=repair_data,
                    repair_response_text=repaired_text,
                ) from repair_exc
        results = finalize_results(parsed, theme_ids=validated["theme_ids"], policy_version=validated["policy_version"])
        for row in results:
            row["model_response"] = raw_text
            row["format_repair_response"] = repaired_text
        return results

    def classify_images(
        self,
        images: list[ImageSource],
        policy_set: dict,
        *,
        batch_size: int = 4,
    ) -> list[dict]:
        if batch_size < 1 or batch_size > MAX_BATCH_SIZE:
            raise ScoringError(f"batch_size 必须在 1~{MAX_BATCH_SIZE} 之间。")
        validate_frozen_policy_set(policy_set)
        all_results: list[dict] = []
        for start in range(0, len(images), batch_size):
            batch = images[start:start + batch_size]
            batch_results = self.classify_batch(batch, policy_set)
            for local_index, row in enumerate(batch_results, start=0):
                global_index = start + local_index + 1
                source = batch[local_index]
                source_name = Path(source).name if isinstance(source, (str, Path)) else f"image_{global_index:04d}"
                row["original_index"] = global_index
                row["source_name"] = source_name
                row.pop("index", None)
                all_results.append(row)
        return attach_theme_names(all_results, policy_set)

    def classify_and_rank(
        self,
        images: list[ImageSource],
        policy_set: dict,
        *,
        batch_size: int = 4,
    ) -> dict:
        results = self.classify_images(images, policy_set, batch_size=batch_size)
        return {
            "results": results,
            "ranked_by_theme": rank_by_theme(results, policy_set),
            "policy_version": policy_set["policy_version"],
        }
