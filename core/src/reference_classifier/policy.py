from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from .exceptions import PolicyError
from .utils import canonical_json, clean_text, deep_copy_json, fingerprint, string_list

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-397B-A17B"
MAX_DIRECTION_PROMPT_CHARS = 3000
POLICY_SCHEMA_VERSION = "reference-policy-v1"
POLICY_SET_SCHEMA_VERSION = "reference-policy-set-v1"
MAX_THEME_COUNT = 8

SCORING_DEFINITION = {
    "scale": {"min": 0, "max": 100},
    "principle": "每张候选图片都必须独立相对于本 Policy 的固定标准评分；不得只在当前批次内部做相对排名。",
    "anchors": [
        {"min": 90, "max": 100, "label": "极高匹配", "definition": "核心视觉特征与参考标准高度一致，仅有轻微差异。"},
        {"min": 75, "max": 89, "label": "高匹配", "definition": "主要视觉特征一致，存在少量不影响整体方向的差异。"},
        {"min": 55, "max": 74, "label": "中等匹配", "definition": "部分关键特征一致，但存在明显偏差。"},
        {"min": 30, "max": 54, "label": "低匹配", "definition": "只有少数特征接近，整体视觉方向明显不同。"},
        {"min": 0, "max": 29, "label": "极低匹配", "definition": "核心视觉特征基本不符合参考标准。"},
    ],
}


def _normalize_features(value: Any) -> list[dict]:
    if not isinstance(value, list):
        raise PolicyError("Policy 缺少 core_features。")
    features: list[dict] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            continue
        name = clean_text(item.get("name") or item.get("label"), max_chars=80)
        description = clean_text(item.get("description") or item.get("criteria"), max_chars=700)
        if not name or not description:
            continue
        try:
            weight = float(item.get("weight", 0) or 0)
        except Exception:
            weight = 0.0
        weight = max(0.0, min(weight, 1.0))
        features.append({
            "id": f"feature_{index + 1:02d}",
            "name": name,
            "description": description,
            "weight": weight,
            "positive_signals": string_list(item.get("positive_signals") or item.get("positive") or [], max_items=6),
            "negative_signals": string_list(item.get("negative_signals") or item.get("negative") or [], max_items=6),
        })
        if len(features) >= 6:
            break
    if len(features) < 3:
        raise PolicyError("Policy 的核心特征不足 3 项，无法形成稳定评分标准。")
    total = sum(float(item["weight"]) for item in features)
    normalized = [1.0 / len(features)] * len(features) if total <= 0 else [float(item["weight"]) / total for item in features]
    rounded = [round(value, 4) for value in normalized]
    if rounded:
        rounded[-1] = round(1.0 - sum(rounded[:-1]), 4)
    for item, weight in zip(features, rounded):
        item["weight"] = weight
    return features


def normalize_policy(raw_policy: dict, *, theme_name: str, direction_prompt: str = "") -> dict:
    if not isinstance(raw_policy, dict):
        raise PolicyError("Policy 数据格式无效。")
    theme_name = clean_text(theme_name, max_chars=120) or "未命名主题"
    direction_prompt = clean_text(direction_prompt, max_chars=MAX_DIRECTION_PROMPT_CHARS)
    summary = clean_text(raw_policy.get("reference_summary") or raw_policy.get("summary") or raw_policy.get("reference_analysis"), max_chars=1800)
    if not summary:
        raise PolicyError("Policy 缺少参考图摘要。")
    direction_summary = clean_text(
        raw_policy.get("analysis_direction") or raw_policy.get("direction_summary") or direction_prompt or "由 AI 自动提取参考图中最显著、稳定、适合作为匹配依据的视觉特征。",
        max_chars=1000,
    )
    primary_goal = clean_text(raw_policy.get("primary_goal") or raw_policy.get("goal") or "按照冻结后的视觉标准判断候选图片与本主题参考图的匹配程度。", max_chars=1000)
    features = _normalize_features(raw_policy.get("core_features") or raw_policy.get("dimensions") or raw_policy.get("features"))
    positive_rules = string_list(raw_policy.get("positive_rules") or raw_policy.get("positive_signals") or [], max_items=10, max_chars=360)
    negative_rules = string_list(raw_policy.get("negative_rules") or raw_policy.get("negative_signals") or [], max_items=10, max_chars=360)
    if not positive_rules:
        for feature in features:
            positive_rules.extend(feature["positive_signals"][:2])
        positive_rules = string_list(positive_rules, max_items=10, max_chars=360)
    if not negative_rules:
        for feature in features:
            negative_rules.extend(feature["negative_signals"][:2])
        negative_rules = string_list(negative_rules, max_items=10, max_chars=360)
    return {
        "schema_version": POLICY_SCHEMA_VERSION,
        "theme_name": theme_name,
        "analysis_basis": {
            "mode": "user_guided" if direction_prompt else "auto_visual_analysis",
            "user_prompt": direction_prompt,
            "analysis_direction": direction_summary,
        },
        "reference_summary": summary,
        "primary_goal": primary_goal,
        "core_features": features,
        "positive_rules": positive_rules,
        "negative_rules": negative_rules,
        "scoring_definition": SCORING_DEFINITION,
    }


def validate_normalized_policy(policy: Any, *, theme_name: str = "") -> dict:
    if not isinstance(policy, dict):
        raise PolicyError("Policy 不是有效对象。")
    if policy.get("schema_version") != POLICY_SCHEMA_VERSION:
        raise PolicyError("Policy schema_version 不匹配，请重新解析该主题参考图。")
    expected_name = clean_text(theme_name, max_chars=120)
    actual_name = clean_text(policy.get("theme_name"), max_chars=120)
    if not actual_name:
        raise PolicyError("Policy 缺少 theme_name。")
    if expected_name and actual_name != expected_name:
        raise PolicyError(f"Policy 与主题名称不一致：当前主题为“{expected_name}”，Policy 绑定为“{actual_name}”。")
    basis = policy.get("analysis_basis")
    if not isinstance(basis, dict):
        raise PolicyError("Policy 缺少 analysis_basis。")
    if basis.get("mode") not in ("user_guided", "auto_visual_analysis"):
        raise PolicyError("Policy analysis_basis.mode 无效。")
    if not clean_text(basis.get("analysis_direction"), max_chars=1000):
        raise PolicyError("Policy 缺少 analysis_direction。")
    if not clean_text(policy.get("reference_summary"), max_chars=1800):
        raise PolicyError("Policy 缺少 reference_summary。")
    if not clean_text(policy.get("primary_goal"), max_chars=1000):
        raise PolicyError("Policy 缺少 primary_goal。")
    features = policy.get("core_features")
    if not isinstance(features, list) or not (3 <= len(features) <= 6):
        raise PolicyError("Policy core_features 必须包含 3~6 项。")
    feature_ids: set[str] = set()
    weight_total = 0.0
    for index, feature in enumerate(features, start=1):
        if not isinstance(feature, dict):
            raise PolicyError(f"Policy 第 {index} 个核心特征格式无效。")
        fid = clean_text(feature.get("id"), max_chars=80)
        name = clean_text(feature.get("name"), max_chars=80)
        desc = clean_text(feature.get("description"), max_chars=700)
        if not fid or fid in feature_ids:
            raise PolicyError("Policy 核心特征 id 缺失或重复。")
        feature_ids.add(fid)
        if not name or not desc:
            raise PolicyError(f"Policy 核心特征 {fid} 缺少名称或判断标准。")
        try:
            weight = float(feature.get("weight"))
        except Exception as exc:
            raise PolicyError(f"Policy 核心特征 {fid} 的 weight 无效。") from exc
        if weight < 0 or weight > 1:
            raise PolicyError(f"Policy 核心特征 {fid} 的 weight 超出 0~1。")
        weight_total += weight
    if abs(weight_total - 1.0) > 0.002:
        raise PolicyError(f"Policy 核心特征权重总和必须为 1，当前为 {weight_total:.4f}。")
    if not string_list(policy.get("positive_rules"), max_items=10, max_chars=360):
        raise PolicyError("Policy 缺少 positive_rules。")
    if not string_list(policy.get("negative_rules"), max_items=10, max_chars=360):
        raise PolicyError("Policy 缺少 negative_rules。")
    scoring = policy.get("scoring_definition")
    if not isinstance(scoring, dict):
        raise PolicyError("Policy 缺少 scoring_definition。")
    scale = scoring.get("scale") or {}
    if scale.get("min") != 0 or scale.get("max") != 100:
        raise PolicyError("Policy 评分范围必须固定为 0~100。")
    anchors = scoring.get("anchors")
    if not isinstance(anchors, list) or len(anchors) != len(SCORING_DEFINITION["anchors"]):
        raise PolicyError("Policy 评分锚点不完整。")
    return policy


def build_policy_prompt(theme_name: str, direction_prompt: str = "") -> str:
    theme_name = clean_text(theme_name, max_chars=120) or "未命名主题"
    direction_prompt = clean_text(direction_prompt, max_chars=MAX_DIRECTION_PROMPT_CHARS)
    if direction_prompt:
        direction_block = f"【用户指定的分析方向】\n{direction_prompt}\n\n这是最高优先级约束。你必须按照这个方向理解参考图，并尽量忽略与该方向无关的视觉属性。"
    else:
        direction_block = "【用户未指定分析方向】\n请自动找出参考图中最显著、稳定、可重复判断、适合作为后续图片匹配依据的视觉特征。优先选择跨图片仍可客观比较的属性，避免把偶然的小细节当成核心标准。"
    return f'''你是 Reference Policy Analyzer。你的任务不是分类数据集，而是只分析这一张参考图，并把分析结果转成一份稳定、可重复使用的视觉匹配 Policy。\n\n【主题名称】\n{theme_name}\n\n{direction_block}\n\n【目标】\n1. 提炼参考图的整体视觉方向。\n2. 提取 3~6 个最重要、彼此尽量不重复的核心特征。\n3. 为核心特征分配 weight，数值范围 0~1；后端会再做归一化。\n4. 每个核心特征都给出可观察的 positive_signals 和 negative_signals。\n5. 给出全局 positive_rules 与 negative_rules，用于后续候选图评分。\n6. 不要创建图片类别，不要输出 high/medium/low 文件夹，不要执行数据集分类。\n7. 不要因为主题名称猜测不存在于参考图中的内容，只根据图像证据与用户分析方向建立标准。\n8. 输出内容要具体、可执行，避免“高级感、好看、自然”等没有判断依据的空泛词；如果使用这类概念，必须说明可观察特征。\n9. 保持判断维度稳定：同一张参考图和同一分析方向再次解析时，应尽量得到相同的核心维度与优先级。\n\n只返回一个 JSON 对象，不要 Markdown，不要解释。严格使用下面结构：\n{{\n  "analysis_direction": "一句话说明本次分析重点",\n  "reference_summary": "对参考图最关键视觉特征的客观摘要",\n  "primary_goal": "后续候选图片应该与什么视觉标准进行比较",\n  "core_features": [{{"name": "核心特征名称", "description": "具体、可观察、可比较的判断标准", "weight": 0.30, "positive_signals": ["符合该特征的可观察信号"], "negative_signals": ["偏离该特征的可观察信号"]}}],\n  "positive_rules": ["整体正向判断规则"],\n  "negative_rules": ["整体负向判断规则"]\n}}'''


def freeze_policy_set(*, model_id: str, themes: list[dict]) -> dict:
    model_id = clean_text(model_id or DEFAULT_MODEL_ID, max_chars=240)
    if not isinstance(themes, list) or not themes:
        raise PolicyError("没有可冻结的主题。")
    if len(themes) > MAX_THEME_COUNT:
        raise PolicyError(f"当前版本最多支持 {MAX_THEME_COUNT} 个主题。")
    seen_ids: set[str] = set()
    seen_names: set[str] = set()
    frozen_themes: list[dict] = []
    policy_map: dict[str, dict] = {}
    fingerprints: dict[str, str] = {}
    for index, item in enumerate(themes, start=1):
        if not isinstance(item, dict):
            raise PolicyError(f"主题 {index} 数据格式无效。")
        theme_id = clean_text(item.get("theme_id"), max_chars=100)
        theme_name = clean_text(item.get("name") or item.get("theme_name"), max_chars=120)
        if not theme_id:
            raise PolicyError(f"主题 {index} 缺少 theme_id。")
        if theme_id in seen_ids:
            raise PolicyError(f"theme_id 重复：{theme_id}。")
        seen_ids.add(theme_id)
        if not theme_name:
            raise PolicyError(f"主题 {index} 缺少主题名称。")
        if theme_name.casefold() in seen_names:
            raise PolicyError(f"主题名称重复：{theme_name}。")
        seen_names.add(theme_name.casefold())
        ref_meta = item.get("reference_image")
        if not isinstance(ref_meta, dict) or not clean_text(ref_meta.get("name"), max_chars=300):
            raise PolicyError(f"主题“{theme_name}”缺少参考图绑定信息。")
        policy_model_id = clean_text(item.get("policy_model_id") or model_id, max_chars=240)
        if policy_model_id != model_id:
            raise PolicyError(f"主题“{theme_name}”的 Policy 使用模型 {policy_model_id} 生成，与当前模型 {model_id} 不一致。")
        policy = item.get("policy")
        validate_normalized_policy(policy, theme_name=theme_name)
        policy_copy = deep_copy_json(policy)
        policy_copy.pop("binding", None)
        policy_copy.pop("policy_fingerprint", None)
        binding = {
            "theme_id": theme_id,
            "theme_name": theme_name,
            "reference_image": {
                "name": clean_text(ref_meta.get("name"), max_chars=300),
                "size": int(ref_meta.get("size") or 0),
                "type": clean_text(ref_meta.get("type"), max_chars=120),
                "last_modified": int(ref_meta.get("last_modified") or 0),
            },
            "direction_prompt": clean_text(item.get("direction_prompt"), max_chars=MAX_DIRECTION_PROMPT_CHARS),
        }
        policy_fp = fingerprint({"binding": binding, "policy": policy_copy}, prefix="policy")
        policy_copy["binding"] = binding
        policy_copy["policy_fingerprint"] = policy_fp
        policy_map[theme_id] = policy_copy
        fingerprints[theme_id] = policy_fp
        frozen_themes.append({
            "theme_id": theme_id,
            "name": theme_name,
            "reference_image": binding["reference_image"],
            "direction_prompt": binding["direction_prompt"],
            "policy": policy_copy,
            "policy_frozen": True,
            "policy_status": "frozen",
            "policy_model_id": policy_model_id,
            "policy_fingerprint": policy_fp,
        })
    version_source = {
        "schema_version": POLICY_SET_SCHEMA_VERSION,
        "model_id": model_id,
        "themes": sorted([
            {"theme_id": item["theme_id"], "name": item["name"], "policy_fingerprint": item["policy_fingerprint"]}
            for item in frozen_themes
        ], key=lambda item: item["theme_id"]),
    }
    policy_version = fingerprint(version_source, prefix="pset", chars=20)
    return {
        "schema_version": POLICY_SET_SCHEMA_VERSION,
        "policy_schema_version": POLICY_SCHEMA_VERSION,
        "policy_version": policy_version,
        "policies_ready": True,
        "policies_frozen": True,
        "theme_count": len(frozen_themes),
        "model_id": model_id,
        "frozen_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "theme_ids": [item["theme_id"] for item in frozen_themes],
        "policy_fingerprints": fingerprints,
        "themes": frozen_themes,
        "policies": policy_map,
    }
