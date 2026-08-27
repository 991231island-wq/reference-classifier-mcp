from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from . import __version__
from .engine import ReferenceClassifier
from .exceptions import ReferenceClassifierError
from .policy import DEFAULT_MODEL_ID
from .providers import ModelScopeProvider


def _image_info(path_value: str) -> dict[str, Any]:
    path = Path(path_value).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"图片不存在：{path}")
    try:
        with Image.open(path) as image:
            fmt = image.format or "unknown"
            image = ImageOps.exif_transpose(image)
            width, height = image.size
    except Exception as exc:
        raise ValueError(f"无法解析图片 {path.name}：{exc}") from exc
    return {
        "path": str(path),
        "name": path.name,
        "bytes": path.stat().st_size,
        "width": width,
        "height": height,
        "format": fmt,
    }


def _print_image(label: str, info: dict[str, Any]) -> None:
    print(f"{label}: {info['name']} · {info['width']}×{info['height']} · {info['format']} · {info['bytes']} bytes")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reference-classifier-smoke",
        description="Real ModelScope smoke test for Reference Classifier Core. Token is read from MODELSCOPE_TOKEN by default.",
    )
    parser.add_argument("--reference", required=True, help="第一张参考图路径")
    parser.add_argument("--theme-name", default="主题 A", help="第一主题名称")
    parser.add_argument("--description", default="", help="第一主题分析方向")
    parser.add_argument("--reference-b", help="可选：第二张参考图路径；提供后会真实测试多主题竞争")
    parser.add_argument("--theme-name-b", default="主题 B", help="第二主题名称")
    parser.add_argument("--description-b", default="", help="第二主题分析方向")
    parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        help="待分类图片路径，可重复 1~8 次，例如 --candidate a.jpg --candidate b.jpg",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="ModelScope 模型 ID")
    parser.add_argument("--token", default="", help="ModelScope token；更推荐使用 MODELSCOPE_TOKEN 环境变量")
    parser.add_argument("--timeout", type=int, default=120, help="单次 HTTP 超时秒数，默认 120")
    parser.add_argument("--max-attempts", type=int, default=2, help="Provider 网络重试次数，默认 2")
    parser.add_argument("--analyze-only", action="store_true", help="只验证参考图→Policy→Freeze，不执行候选图分类")
    parser.add_argument("--dry-run", action="store_true", help="只检查参数和图片，不访问网络、不消耗 API")
    parser.add_argument("--output", help="将结构化 smoke test 结果写入 JSON 文件")
    parser.add_argument("--show-policy", action="store_true", help="在终端打印完整 Policy（默认只打印摘要）")
    return parser


def _save_output(path_value: str | None, payload: dict[str, Any]) -> None:
    if not path_value:
        return
    path = Path(path_value).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已保存：{path}")


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if len(args.candidate) > 8:
        print("[INPUT ERROR] --candidate 最多提供 8 张。", file=sys.stderr)
        return 2
    if not args.analyze_only and not args.dry_run and not args.candidate:
        print("[INPUT ERROR] 完整 smoke test 至少需要一个 --candidate；或使用 --analyze-only。", file=sys.stderr)
        return 2

    try:
        ref_a_info = _image_info(args.reference)
        ref_b_info = _image_info(args.reference_b) if args.reference_b else None
        candidate_infos = [_image_info(item) for item in args.candidate]
    except ValueError as exc:
        print(f"[INPUT ERROR] {exc}", file=sys.stderr)
        return 2

    reference_count = 1 + int(ref_b_info is not None)
    planned_min_calls = reference_count + (0 if args.analyze_only else (1 if args.candidate else 0))

    print(f"Reference Classifier Core v{__version__}")
    print(f"Model: {args.model}")
    _print_image("Reference A", ref_a_info)
    if ref_b_info:
        _print_image("Reference B", ref_b_info)
    for index, info in enumerate(candidate_infos, 1):
        _print_image(f"Candidate {index}", info)
    print(f"预计最少 API 请求：{planned_min_calls} 次（格式修复或网络重试可能增加请求）")

    if args.dry_run:
        payload = {
            "ok": True,
            "dry_run": True,
            "version": __version__,
            "model": args.model,
            "reference_count": reference_count,
            "candidate_count": len(candidate_infos),
            "planned_min_api_calls": planned_min_calls,
            "references": [ref_a_info] + ([ref_b_info] if ref_b_info else []),
            "candidates": candidate_infos,
        }
        _save_output(args.output, payload)
        print("[PASS] Dry run 完成：未访问网络，未调用模型。")
        return 0

    token = str(args.token or os.environ.get("MODELSCOPE_TOKEN", "")).strip()
    if not token:
        print("[INPUT ERROR] 缺少 ModelScope token。请设置 MODELSCOPE_TOKEN 环境变量。", file=sys.stderr)
        return 2

    provider = ModelScopeProvider(token=token, timeout=args.timeout, max_attempts=args.max_attempts)
    engine = ReferenceClassifier(provider, model_id=args.model)

    try:
        print("\n[1] 分析参考图 A …")
        theme_a = engine.analyze_reference(
            theme_id="theme_001",
            theme_name=args.theme_name,
            reference_image=ref_a_info["path"],
            direction_prompt=args.description,
        )
        print(f"    ✓ Policy A ready · repaired={theme_a.get('repaired', False)}")

        themes = [theme_a]
        if ref_b_info:
            print("[2] 分析参考图 B …")
            theme_b = engine.analyze_reference(
                theme_id="theme_002",
                theme_name=args.theme_name_b,
                reference_image=ref_b_info["path"],
                direction_prompt=args.description_b,
            )
            themes.append(theme_b)
            print(f"    ✓ Policy B ready · repaired={theme_b.get('repaired', False)}")

        policy_set = engine.freeze(themes)
        print(f"    ✓ Frozen Policy Set · version={policy_set['policy_version']}")

        payload: dict[str, Any] = {
            "ok": True,
            "dry_run": False,
            "version": __version__,
            "model": args.model,
            "policy_version": policy_set["policy_version"],
            "themes": [],
            "results": [],
        }
        for item in themes:
            policy = item["policy"]
            row = {
                "theme_id": item["theme_id"],
                "name": item["name"],
                "repaired": item.get("repaired", False),
                "reference_summary": policy.get("reference_summary", ""),
                "core_features": policy.get("core_features", []),
            }
            payload["themes"].append(row)
            print(f"    · {item['name']}: {policy.get('reference_summary', '')[:120]}")
            if args.show_policy:
                print(json.dumps(policy, ensure_ascii=False, indent=2))

        if not args.analyze_only:
            print("\n[3] 执行候选图分类 …")
            result = engine.classify_and_rank([info["path"] for info in candidate_infos], policy_set)
            payload["results"] = result["results"]
            payload["ranked_by_theme"] = result["ranked_by_theme"]
            for row in result["results"]:
                scores = ", ".join(f"{k}={v}" for k, v in row.get("theme_scores", {}).items())
                print(
                    f"    ✓ {row.get('source_name')} → {row.get('best_theme_name', row.get('best_theme'))} "
                    f"({row.get('similarity_score')}) · {scores}"
                )

        _save_output(args.output, payload)
        print("\n[PASS] 真实 ModelScope smoke test 通过。")
        return 0
    except ReferenceClassifierError as exc:
        print(f"\n[FAIL] Core/Provider error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3
    except Exception as exc:
        print(f"\n[FAIL] Unexpected error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
