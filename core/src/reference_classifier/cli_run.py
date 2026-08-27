from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__
from .batch_runner import BatchClassificationRunner, clear_output_dir
from .engine import ReferenceClassifier
from .exceptions import ReferenceClassifierError
from .policy import DEFAULT_MODEL_ID
from .providers import ModelScopeProvider, OpenAICompatibleProvider
from .theme_package import load_theme_package


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reference-classifier-run",
        description="Batch classify an image directory using a 创空间 .album-theme.zip theme package.",
    )
    parser.add_argument("--theme-package", required=True, help="创空间导出的 .album-theme.zip")
    parser.add_argument("--input", required=True, help="待分类图片目录或单张图片")
    parser.add_argument("--output", required=True, help="输出目录；正式运行要求为空目录，或使用 --resume / --overwrite")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="视觉模型 ID")
    parser.add_argument("--provider", choices=["modelscope", "openai-compatible"], default="modelscope")
    parser.add_argument("--base-url", default="", help="openai-compatible 的 chat/completions 完整 URL")
    parser.add_argument("--api-key-env", default="", help="API Key 环境变量名；默认 ModelScope=MODELSCOPE_TOKEN，兼容接口=OPENAI_API_KEY")
    parser.add_argument("--timeout", type=int, default=120, help="Provider 单次 HTTP 超时秒数")
    parser.add_argument("--max-attempts", type=int, default=2, help="Provider 网络请求最大尝试次数")
    parser.add_argument("--reference-attempts", type=int, default=2, help="每个参考主题分析最大尝试次数")
    parser.add_argument("--batch-attempts", type=int, default=2, help="每个图片批次最大尝试次数")
    parser.add_argument("--batch-size", default="auto", help="auto 或 1~8；默认 auto")
    parser.add_argument("--no-adaptive-split", action="store_true", help="关闭失败后的自动降批量（默认开启：4→2→1）")
    parser.add_argument("--detail", choices=["auto", "fine", "normal", "coarse"], default="auto", help="auto 批处理时的视觉细粒度偏好")
    parser.add_argument("--no-recursive", action="store_true", help="只扫描输入目录第一层")
    parser.add_argument("--resume", action="store_true", help="从 output/.reference-classifier/checkpoint.json 恢复")
    parser.add_argument("--overwrite", action="store_true", help="开始新任务前清空 output；不能与 --resume 同时使用")
    parser.add_argument("--no-zip", action="store_true", help="不生成 classification_output.zip")
    parser.add_argument("--dry-run", action="store_true", help="只检查主题包、图片和批处理计划，不调用 API")
    parser.add_argument("--plan-json", help="dry-run 时可选：保存计划 JSON")
    return parser


def _provider(args: argparse.Namespace):
    if args.provider == "modelscope":
        env_name = args.api_key_env or "MODELSCOPE_TOKEN"
        token = str(os.environ.get(env_name, "")).strip()
        if not token:
            raise ValueError(f"缺少 API Token。请先设置环境变量 {env_name}。")
        return ModelScopeProvider(token=token, timeout=args.timeout, max_attempts=args.max_attempts)
    env_name = args.api_key_env or "OPENAI_API_KEY"
    api_key = str(os.environ.get(env_name, "")).strip()
    if not api_key:
        raise ValueError(f"缺少 API Key。请先设置环境变量 {env_name}。")
    if not str(args.base_url or "").startswith(("http://", "https://")):
        raise ValueError("使用 openai-compatible 时必须提供 --base-url。")
    return OpenAICompatibleProvider(
        api_key=api_key,
        base_url=args.base_url,
        timeout=args.timeout,
        max_attempts=args.max_attempts,
    )


def _progress(event: dict) -> None:
    kind = event.get("event")
    if kind == "reference_started":
        print(f"  [{event['index']}/{event['total']}] 分析主题：{event['name']}（尝试 {event['attempt']}）")
    elif kind == "reference_completed":
        suffix = " · JSON repaired" if event.get("repaired") else ""
        print(f"      ✓ {event['name']}{suffix}")
    elif kind == "reference_skipped":
        print(f"  [{event['index']}/{event['total']}] ✓ {event['name']}（断点已有，跳过 API）")
    elif kind == "reference_attempt_failed":
        print(f"      ! 失败：{event['error']}")
    elif kind == "policy_set_frozen":
        print(f"  ✓ Frozen Policy Set · {event['policy_version']}")
    elif kind == "policy_set_reused":
        print(f"  ✓ Frozen Policy Set · {event['policy_version']}（断点恢复，不重新分析参考图）")
    elif kind == "classification_started":
        print("\n[2/3] 分类图片")
        if event.get("completed_images"):
            print(f"  已从断点恢复 {event['completed_images']}/{event['total_images']} 张")
    elif kind == "batch_started" and int(event.get("attempt") or 1) == 1:
        print(f"  Batch {event['batch']}/{event['total_batches']} · {event['image_count']} 张 …", end="", flush=True)
    elif kind == "batch_completed":
        print(f" ✓  {event['completed_images']}/{event['total_images']}")
    elif kind == "batch_attempt_failed":
        print(f"\n      ! 第 {event['batch']} 批尝试 {event['attempt']} 失败：{event['error']}")
    elif kind == "failure_response_saved":
        label = f" Sub-batch {event.get('batch')}{event.get('subbatch')}" if event.get("subbatch") else f" Batch {event.get('batch')}"
        print(f"      ·{label} 原始响应已保存：{event['path']}")
    elif kind == "batch_split":
        prefix = f"Sub-batch {event['batch']}{event.get('subbatch')}" if event.get("subbatch") else f"Batch {event['batch']}"
        print(
            f"      ↳ {prefix} 自动降批量：{event['original_count']} 张 → "
            f"{event['left_count']} + {event['right_count']}"
        )
    elif kind == "subbatch_started" and int(event.get("attempt") or 1) == 1:
        print(f"      Sub-batch {event['batch']}{event['subbatch']} · {event['image_count']} 张 …", end="", flush=True)
    elif kind == "subbatch_attempt_failed":
        print(
            f"\n          ! Sub-batch {event['batch']}{event['subbatch']} 尝试 {event['attempt']} 失败："
            f"{event['error']}"
        )
    elif kind == "subbatch_completed":
        print(f" ✓  {event['completed_images']}/{event['total_images']}")
    elif kind == "partial_export_completed":
        print(
            f"\n  ✓ 已生成部分结果：{event['completed_images']}/{event['total_images']} 张"
            + (f"\n  ✓ Partial ZIP: {event['zip_path']}" if event.get("zip_path") else "")
        )
    elif kind == "partial_export_failed":
        print(f"\n  ! 部分结果导出失败：{event['error']}")


def _write_plan(path_value: str, payload: dict) -> None:
    path = Path(path_value).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"计划已保存：{path}")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.resume and args.overwrite:
        print("[INPUT ERROR] --resume 与 --overwrite 不能同时使用。", file=sys.stderr)
        return 2

    try:
        package = load_theme_package(args.theme_package)
        # Dry-run deliberately uses no secret and no network. A dummy provider is
        # unnecessary because the runner only needs engine.model_id for planning,
        # so create a tiny local stand-in.
        class _PlanProvider:
            def chat(self, **kwargs):  # pragma: no cover - dry-run never calls it
                raise RuntimeError("dry-run provider must not be called")

            def model_options(self, model_id):
                return {}

        if args.dry_run:
            engine = ReferenceClassifier(_PlanProvider(), model_id=args.model)  # type: ignore[arg-type]
        else:
            engine = ReferenceClassifier(_provider(args), model_id=args.model)

        output = Path(args.output).expanduser().resolve()
        if args.overwrite and output.exists() and not args.dry_run:
            clear_output_dir(output)

        runner = BatchClassificationRunner(
            engine,
            theme_package=package,
            input_path=args.input,
            output_dir=output,
            recursive=not args.no_recursive,
            batch_size=args.batch_size,
            detail=args.detail,
            reference_attempts=args.reference_attempts,
            batch_attempts=args.batch_attempts,
            create_zip=not args.no_zip,
            adaptive_split=not args.no_adaptive_split,
            progress_callback=_progress,
        )
        calls = runner.planned_min_api_calls(resume=args.resume)

        print(f"Reference Classifier Core v{__version__}")
        print(f"主题包：{package.path.name} · {package.theme_count} 个主题")
        print("主题：" + " / ".join(theme.name for theme in package.themes))
        print(f"图片：{len(runner.images)} 张 · {'递归扫描' if not args.no_recursive else '仅第一层'}")
        print(f"模型：{args.model}")
        print(
            f"批处理：{runner.batch_size} 张/批 · {runner.total_batches} 批 · "
            f"模式={runner.batch_plan['mode']} · detail={runner.batch_plan['detail']}"
        )
        print(f"策略：{runner.batch_plan['reason']}")
        print(f"异常降批量：{'开启（最多降到 1 张/批）' if runner.adaptive_split else '关闭'}")
        for warning in runner.batch_plan.get("warnings") or []:
            print(f"⚠ {warning}")
        print(f"预计最低 API 请求：{calls['total']} 次（参考图 {calls['reference_calls']} + 图片批次 {calls['image_batch_calls']}）")

        if args.dry_run:
            payload = {
                "ok": True,
                "dry_run": True,
                "version": __version__,
                "theme_package": package.summary(),
                "image_count": len(runner.images),
                "input_signature": runner.input_signature,
                "batch_plan": runner.batch_plan,
                "total_batches": runner.total_batches,
                "planned_min_api_calls": calls,
                "adaptive_split": runner.adaptive_split,
            }
            if args.plan_json:
                _write_plan(args.plan_json, payload)
            print("[PASS] Dry run 完成：未访问网络，未调用模型。")
            return 0

        print("\n[1/3] 分析/恢复参考主题")
        result = runner.run(resume=args.resume)
        export = result["export"]
        print("\n[3/3] 导出完成")
        for theme_id, count in export["counts"].items():
            name = next((theme.name for theme in package.themes if theme.theme_id == theme_id), theme_id)
            print(f"  ✓ {name}: {count} 张")
        print(f"  ✓ CSV: {export['csv_path']}")
        print(f"  ✓ JSON: {export['result_json_path']}")
        print(f"  ✓ Policy: {export['policy_json_path']}")
        if export.get("zip_path"):
            print(f"  ✓ ZIP: {export['zip_path']}")
        print("\n[PASS] 批量分类完成。原始图片未移动、未覆盖。")
        return 0
    except (ValueError, ReferenceClassifierError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 3
    except Exception as exc:
        print(f"[FAIL] Unexpected error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
