from __future__ import annotations

from typing import Any

from .batching import MAX_BATCH_SIZE
from .exceptions import PolicyError, ScoringError
from .policy import MAX_THEME_COUNT, POLICY_SET_SCHEMA_VERSION, validate_normalized_policy
from .response import extract_json_object
from .utils import canonical_json, clean_text, deep_copy_json, fingerprint

SCORING_CONTRACT_VERSION = "multi-theme-score-v1"


def validate_frozen_policy_set(policy_set: Any, *, claimed_policy_version: str = "") -> dict:
    if not isinstance(policy_set, dict):
        raise ScoringError("缺少 Frozen Policy Set。")
    if policy_set.get("schema_version") != POLICY_SET_SCHEMA_VERSION:
        raise ScoringError("Policy Set schema_version 不匹配。")
    if policy_set.get("policies_ready") is not True or policy_set.get("policies_frozen") is not True:
        raise ScoringError("Policy Set 尚未完成 STANDARD FREEZE。")
    policy_version = clean_text(policy_set.get("policy_version"), max_chars=120)
    if not policy_version:
        raise ScoringError("Frozen Policy Set 缺少 policy_version。")
    claimed = clean_text(claimed_policy_version, max_chars=120)
    if claimed and claimed != policy_version:
        raise ScoringError(f"policy_version 不一致：任务为 {claimed}，Frozen Policy Set 为 {policy_version}。")
    model_id = clean_text(policy_set.get("model_id"), max_chars=240)
    if not model_id:
        raise ScoringError("Frozen Policy Set 缺少 model_id。")
    themes = policy_set.get("themes")
    if not isinstance(themes, list) or not themes:
        raise ScoringError("Frozen Policy Set 没有主题。")
    if len(themes) > MAX_THEME_COUNT:
        raise ScoringError(f"Frozen Policy Set 主题数量超过 {MAX_THEME_COUNT}。")
    if int(policy_set.get("theme_count") or 0) != len(themes):
        raise ScoringError("Frozen Policy Set 的 theme_count 与 themes 不一致。")

    seen_ids: set[str] = set()
    seen_names: set[str] = set()
    normalized_themes: list[dict] = []
    fingerprints: dict[str, str] = {}
    for index, item in enumerate(themes, start=1):
        if not isinstance(item, dict):
            raise ScoringError(f"Frozen Policy Set 第 {index} 个主题格式无效。")
        theme_id = clean_text(item.get("theme_id"), max_chars=100)
        theme_name = clean_text(item.get("name"), max_chars=120)
        if not theme_id or theme_id in seen_ids:
            raise ScoringError(f"Frozen Policy Set 存在缺失或重复 theme_id：{theme_id or index}。")
        seen_ids.add(theme_id)
        if not theme_name:
            raise ScoringError(f"主题 {theme_id} 缺少名称。")
        if theme_name.casefold() in seen_names:
            raise ScoringError(f"Frozen Policy Set 存在重复主题名称：{theme_name}。")
        seen_names.add(theme_name.casefold())
        if item.get("policy_frozen") is not True or item.get("policy_status") != "frozen":
            raise ScoringError(f"主题“{theme_name}”的 Policy 未冻结。")
        if clean_text(item.get("policy_model_id"), max_chars=240) != model_id:
            raise ScoringError(f"主题“{theme_name}”的 Policy 模型与 Frozen Policy Set 不一致。")
        policy = item.get("policy")
        try:
            validate_normalized_policy(policy, theme_name=theme_name)
        except PolicyError as exc:
            raise ScoringError(f"主题“{theme_name}”的 Policy 不完整：{exc}") from exc
        binding = policy.get("binding") if isinstance(policy, dict) else None
        if not isinstance(binding, dict) or clean_text(binding.get("theme_id"), max_chars=100) != theme_id:
            raise ScoringError(f"主题“{theme_name}”的 Policy binding 与 theme_id 不一致。")
        policy_copy = deep_copy_json(policy)
        expected_fp = clean_text(policy_copy.pop("policy_fingerprint", ""), max_chars=120)
        policy_copy.pop("binding", None)
        recomputed_fp = fingerprint({"binding": binding, "policy": policy_copy}, prefix="policy")
        if not expected_fp or expected_fp != recomputed_fp:
            raise ScoringError(f"主题“{theme_name}”的 policy_fingerprint 校验失败。")
        if clean_text(item.get("policy_fingerprint"), max_chars=120) != recomputed_fp:
            raise ScoringError(f"主题“{theme_name}”的冻结指纹与 Policy 不一致。")
        fingerprints[theme_id] = recomputed_fp
        normalized_themes.append({
            "theme_id": theme_id,
            "name": theme_name,
            "policy": policy,
            "policy_fingerprint": recomputed_fp,
        })

    version_source = {
        "schema_version": POLICY_SET_SCHEMA_VERSION,
        "model_id": model_id,
        "themes": sorted([
            {"theme_id": item["theme_id"], "name": item["name"], "policy_fingerprint": item["policy_fingerprint"]}
            for item in normalized_themes
        ], key=lambda item: item["theme_id"]),
    }
    recomputed_version = fingerprint(version_source, prefix="pset", chars=20)
    if recomputed_version != policy_version:
        raise ScoringError("Frozen Policy Set 的 policy_version 校验失败，禁止继续评分。")
    policy_map = policy_set.get("policies")
    if not isinstance(policy_map, dict) or set(policy_map.keys()) != seen_ids:
        raise ScoringError("Frozen Policy Set 的 policies 映射与 theme_ids 不一致。")
    return {
        "policy_version": policy_version,
        "model_id": model_id,
        "theme_ids": [item["theme_id"] for item in normalized_themes],
        "themes": normalized_themes,
        "policy_fingerprints": fingerprints,
    }


def _compact_policy_for_prompt(theme: dict) -> dict:
    policy = theme["policy"]
    return {
        "theme_id": theme["theme_id"],
        "theme_name": theme["name"],
        "analysis_direction": policy.get("analysis_basis", {}).get("analysis_direction", ""),
        "reference_summary": policy.get("reference_summary", ""),
        "primary_goal": policy.get("primary_goal", ""),
        "core_features": [{
            "name": feature.get("name", ""),
            "description": feature.get("description", ""),
            "weight": feature.get("weight", 0),
            "positive_signals": feature.get("positive_signals", []),
            "negative_signals": feature.get("negative_signals", []),
        } for feature in policy.get("core_features", [])],
        "positive_rules": policy.get("positive_rules", []),
        "negative_rules": policy.get("negative_rules", []),
        "scoring_definition": policy.get("scoring_definition", {}),
    }


def build_scoring_prompt(policy_set: dict, image_count: int) -> str:
    validated = validate_frozen_policy_set(policy_set)
    if image_count < 1 or image_count > MAX_BATCH_SIZE:
        raise ScoringError(f"单批图片数量必须为 1~{MAX_BATCH_SIZE}。")
    theme_ids = validated["theme_ids"]
    policies = [_compact_policy_for_prompt(theme) for theme in validated["themes"]]
    output_template = {
        str(index): {"theme_scores": {theme_id: 0 for theme_id in theme_ids}}
        for index in range(1, image_count + 1)
    }
    return (
        "你是 Multi-Theme Absolute Scorer。你看到的是一张临时 Contact Sheet，里面有 "
        f"{image_count} 张彼此独立的候选图片，左上角编号为 1 到 {image_count}。\n\n"
        f"【Frozen Policy Set】policy_version={validated['policy_version']}\n"
        "下面每个主题 Policy 都已经 STANDARD FREEZE。禁止修改、重新解释、合并或创建新的 Policy。\n"
        + canonical_json(policies)
        + "\n\n【绝对评分规则】\n"
        "1. 对每张候选图片、每个主题分别独立评分，范围固定为 0~100 的整数。\n"
        "2. 分数表示该候选图片相对于该主题 Frozen Policy 的绝对匹配程度，不是当前批次内部的相对名次。\n"
        f"3. 严禁因为一张图是当前 {image_count} 张里最像的，就自动给它高分；即使它是本批次最佳，如果只弱匹配 Policy，也应给低分。\n"
        "4. 严禁为了拉开当前批次差异而人为扩大分差；不同批次中视觉条件相近的图片应该得到接近的分数。\n"
        f"5. 每张图片必须独立判断，不得用其他图片的表现去抬高或压低图片 1~{image_count} 的分数。\n"
        "6. 必须严格使用每份 Policy 自带的 0~100 scoring_definition 与核心特征权重作为标尺。\n"
        "7. 对所有 theme_id 都必须返回一个分数，不得遗漏，不得创造新的 theme_id。\n"
        "8. 不要返回 best_theme、similarity_score 或 confidence；后端会从完整 theme_scores 统一计算，避免逻辑冲突。\n"
        "9. 只返回 JSON，不要解释，不要 Markdown。\n\n"
        "严格返回以下结构，并把 0 替换成实际评分：\n"
        + canonical_json(output_template)
    )


def extract_theme_scores(raw_obj: dict, *, image_count: int, theme_ids: list[str]) -> dict[int, dict[str, int]]:
    if not isinstance(raw_obj, dict):
        raise ScoringError("评分结果不是 JSON 对象。")
    for wrapper in ("results", "scores", "images"):
        candidate = raw_obj.get(wrapper)
        if isinstance(candidate, dict):
            raw_obj = candidate
            break
    result: dict[int, dict[str, int]] = {}
    for index in range(1, image_count + 1):
        item = None
        for key in (str(index), index, f"image_{index}", f"图片{index}"):
            if key in raw_obj:
                item = raw_obj[key]
                break
        if not isinstance(item, dict):
            raise ScoringError(f"评分结果缺少图片 {index}。")
        score_map = item.get("theme_scores") if isinstance(item.get("theme_scores"), dict) else item
        if not isinstance(score_map, dict):
            raise ScoringError(f"图片 {index} 缺少 theme_scores。")
        normalized: dict[str, int] = {}
        for theme_id in theme_ids:
            if theme_id not in score_map:
                raise ScoringError(f"图片 {index} 缺少主题 {theme_id} 的分数。")
            try:
                value = float(score_map[theme_id])
            except Exception as exc:
                raise ScoringError(f"图片 {index} 的主题 {theme_id} 分数不是数字。") from exc
            if value < 0 or value > 100:
                raise ScoringError(f"图片 {index} 的主题 {theme_id} 分数超出 0~100。")
            normalized[theme_id] = int(round(value))
        result[index] = normalized
    return result


def extract_batch_scores(response_text: str, *, image_count: int, theme_ids: list[str]) -> dict[int, dict[str, int]]:
    try:
        obj = extract_json_object(response_text)
    except PolicyError as exc:
        raise ScoringError(str(exc)) from exc
    return extract_theme_scores(obj, image_count=image_count, theme_ids=theme_ids)


def assignment_confidence(best_score: int, second_score: int | None) -> float:
    if second_score is None:
        return round(max(0.0, min(1.0, best_score / 100.0)), 2)
    margin = max(0, best_score - second_score)
    value = 0.60 * (best_score / 100.0) + 0.40 * min(1.0, margin / 25.0)
    return round(max(0.0, min(1.0, value)), 2)


def finalize_results(scores: dict[int, dict[str, int]], *, theme_ids: list[str], policy_version: str) -> list[dict]:
    results: list[dict] = []
    for index in sorted(scores):
        score_map = scores[index]
        ranked = sorted(
            ((theme_id, score_map[theme_id], theme_ids.index(theme_id)) for theme_id in theme_ids),
            key=lambda item: (-item[1], item[2]),
        )
        best_theme, best_score, _ = ranked[0]
        second_theme = ranked[1][0] if len(ranked) > 1 else None
        second_score = ranked[1][1] if len(ranked) > 1 else None
        margin = best_score - second_score if second_score is not None else best_score
        results.append({
            "index": index,
            "theme_scores": {theme_id: score_map[theme_id] for theme_id in theme_ids},
            "best_theme": best_theme,
            "similarity_score": best_score,
            "confidence": assignment_confidence(best_score, second_score),
            "second_theme": second_theme,
            "second_score": second_score,
            "score_margin": margin,
            "policy_version": policy_version,
            "score_contract_version": SCORING_CONTRACT_VERSION,
        })
    return results
