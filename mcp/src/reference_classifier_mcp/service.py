from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

from reference_classifier import (
    BatchClassificationRunner,
    BatchRunError,
    ReferenceClassifier,
    ResponseStructureError,
    ScoringError,
    ScoringResponseError,
    attach_theme_names,
    inspect_theme_package as core_inspect_theme_package,
    load_theme_package,
    rank_by_theme,
    resolve_batch_plan,
    validate_frozen_policy_set,
)
from reference_classifier.batch_runner import clear_output_dir
from reference_classifier.checkpoint import checkpoint_path, load_checkpoint, save_checkpoint

from .cache import POLICY_CACHE, CachedPolicy
from .config import ProviderConfig, ProviderName, build_engine

DetailLevel = Literal["auto", "fine", "normal", "coarse"]
BatchSizeArg = str | int


def _clean_policy_set(policy_set: dict[str, Any]) -> dict[str, Any]:
    data = json.loads(json.dumps(policy_set, ensure_ascii=False, default=str))
    themes = data.get("themes") or []
    for theme in themes:
        if isinstance(theme, dict):
            theme.pop("model_response", None)
    return data


def _cache_namespace(config: ProviderConfig) -> str:
    return config.cache_namespace()




def _runtime_provider(config: ProviderConfig) -> str:
    try:
        return config.resolved_provider()
    except ValueError:
        return str(config.provider or "auto")

def _provider_config(
    *,
    provider: ProviderName,
    model_id: str,
    base_url: str,
    api_key_env: str,
    timeout: int,
    max_attempts: int,
) -> ProviderConfig:
    return ProviderConfig(
        provider=provider,
        model_id=model_id,
        base_url=base_url,
        api_key_env=api_key_env,
        timeout=timeout,
        max_attempts=max_attempts,
    )


def _cache_key_for(package_signature: str, config: ProviderConfig, model_id: str) -> str:
    return POLICY_CACHE.make_key(
        theme_signature=package_signature,
        provider=_cache_namespace(config),
        model_id=model_id,
    )


def _api_call_report(
    engine: ReferenceClassifier,
    *,
    planned_minimum_this_call: int,
    planned_minimum_without_reuse: int,
    minimum_calls_avoided: int = 0,
    policy_cache_hit: bool = False,
    adaptive_split_count: int = 0,
) -> dict[str, Any]:
    accounting = engine.get_api_call_accounting()
    actual = accounting.get("actual_api_calls") or {}
    return {
        "planned_minimum_this_call": int(planned_minimum_this_call),
        "planned_minimum_without_reuse": int(planned_minimum_without_reuse),
        "actual_total": int(actual.get("total") or 0),
        "actual_by_purpose": {key: int(value) for key, value in actual.items() if key != "total"},
        "logical_model_calls": accounting.get("logical_model_calls") or {},
        "reference_analysis_calls": int(accounting.get("reference_analysis_calls") or 0),
        "classification_calls": int(accounting.get("classification_calls") or 0),
        "format_repair_calls": int(accounting.get("format_repair_calls") or 0),
        "provider_retry_calls": int(accounting.get("provider_retry_calls") or 0),
        "adaptive_split_count": int(adaptive_split_count),
        "minimum_calls_avoided": int(minimum_calls_avoided),
        "policy_cache_hit": bool(policy_cache_hit),
        "note": "actual_total 统计真实 Provider 请求尝试次数；planned/minimum_calls_avoided 是最低调用预算，不包含潜在格式修复、重试或降批量。",
    }


def _checkpoint_summary(output_dir: str | Path) -> dict[str, Any]:
    try:
        cp = checkpoint_path(output_dir)
        if not cp.is_file():
            return {"checkpoint": str(cp), "exists": False}
        state = load_checkpoint(cp)
        return {
            "checkpoint": str(cp),
            "exists": True,
            "status": state.get("status", ""),
            "completed_images": int(state.get("completed_images") or len(state.get("results") or [])),
            "total_images": int(state.get("total_images") or 0),
            "completed_batches": int(state.get("completed_batches") or 0),
            "total_batches": int(state.get("total_batches") or 0),
            "last_error": str(state.get("last_error") or ""),
            "policy_version": str((state.get("policy_set") or {}).get("policy_version") or ""),
        }
    except Exception as exc:
        return {"exists": False, "checkpoint_error": str(exc)}


def tool_error(tool_name: str, exc: Exception, **context: Any) -> dict[str, Any]:
    details: dict[str, Any] = {}
    output_dir = context.get("output_dir")
    if output_dir:
        details["run_state"] = _checkpoint_summary(output_dir)
    for attr in ("response_shape", "response_text", "repair_response_text"):
        value = getattr(exc, attr, None)
        if value:
            details[attr] = str(value)[:2000]
    api_calls = getattr(exc, "api_calls", None)
    payload = {
        "ok": False,
        "tool": tool_name,
        "error": {
            "type": type(exc).__name__,
            "message": str(exc),
            "retryable": isinstance(exc, (BatchRunError, ScoringError, ResponseStructureError, ScoringResponseError)),
            "details": details,
        },
    }
    if isinstance(api_calls, dict):
        payload["api_calls"] = api_calls
    return payload


def _attach_api_calls_to_exception(exc: Exception, api_calls: dict[str, Any]) -> Exception:
    try:
        setattr(exc, "api_calls", api_calls)
    except Exception:
        pass
    return exc


def inspect_theme_package(theme_package: str) -> dict[str, Any]:
    """Inspect a portable 创空间 .album-theme.zip without calling any AI model."""
    return {
        "ok": True,
        "theme_package": core_inspect_theme_package(theme_package),
        "api_calls": {
            "planned_minimum_this_call": 0,
            "actual_total": 0,
            "minimum_calls_avoided": 0,
        },
    }


def _analyze_with_engine(
    engine: ReferenceClassifier,
    theme_package: str,
    *,
    cache_namespace: str,
) -> tuple[dict[str, Any], dict[str, Any], str, bool]:
    package = load_theme_package(theme_package)
    cache_key = POLICY_CACHE.make_key(
        theme_signature=package.signature,
        provider=cache_namespace,
        model_id=engine.model_id,
    )
    cached = POLICY_CACHE.get(cache_key)
    if cached is not None:
        return package.summary(), cached.policy_set, cache_key, True

    drafts: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    for definition in package.themes:
        try:
            drafts.append(engine.analyze_reference(**definition.as_engine_input()))
        except Exception as exc:
            failed.append({"theme_id": definition.theme_id, "name": definition.name, "error": str(exc)})
    if failed:
        names = ", ".join(item["name"] for item in failed)
        raise BatchRunError(f"主题分析未全部成功：{names}。失败详情：{failed}")
    policy_set = engine.freeze(drafts)
    POLICY_CACHE.put(CachedPolicy(
        key=cache_key,
        theme_signature=package.signature,
        provider=cache_namespace,
        model_id=engine.model_id,
        policy_set=policy_set,
    ))
    return package.summary(), policy_set, cache_key, False


def analyze_theme_package(
    theme_package: str,
    *,
    provider: ProviderName = "auto",
    model_id: str = "",
    base_url: str = "",
    api_key_env: str = "",
    timeout: int = 120,
    max_attempts: int = 2,
    output_json: str = "",
) -> dict[str, Any]:
    """Analyze every reference in a theme package and freeze one policy set."""
    package_probe = load_theme_package(theme_package)
    config = _provider_config(
        provider=provider,
        model_id=model_id,
        base_url=base_url,
        api_key_env=api_key_env,
        timeout=timeout,
        max_attempts=max_attempts,
    )
    engine = build_engine(config)
    try:
        package_summary, policy_set, cache_key, cache_hit = _analyze_with_engine(
            engine, theme_package, cache_namespace=_cache_namespace(config)
        )
    except Exception as exc:
        report = _api_call_report(
            engine,
            planned_minimum_this_call=package_probe.theme_count,
            planned_minimum_without_reuse=package_probe.theme_count,
        )
        raise _attach_api_calls_to_exception(exc, report)
    clean = _clean_policy_set(policy_set)
    saved = ""
    if output_json:
        path = Path(output_json).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
        saved = str(path)
    theme_count = int(package_summary.get("theme_count") or 0)
    return {
        "ok": True,
        "provider": _runtime_provider(config),
        "model_id": engine.model_id,
        "theme_package": package_summary,
        "policy_version": clean.get("policy_version", ""),
        "policy_set": clean,
        "cache_key": cache_key,
        "policy_cache_hit": cache_hit,
        "cached_for_process": True,
        "saved_policy_json": saved,
        "api_calls": _api_call_report(
            engine,
            planned_minimum_this_call=0 if cache_hit else theme_count,
            planned_minimum_without_reuse=theme_count,
            minimum_calls_avoided=theme_count if cache_hit else 0,
            policy_cache_hit=cache_hit,
        ),
    }


def _classify_small_chunk(
    engine: ReferenceClassifier,
    paths: list[Path],
    policy_set: dict[str, Any],
    *,
    batch_attempts: int,
    adaptive_split: bool,
    contact_cell_px: int,
    stats: dict[str, int],
) -> list[dict[str, Any]]:
    last_exc: Exception | None = None
    for _attempt in range(1, max(1, int(batch_attempts)) + 1):
        stats["classification_attempts"] = stats.get("classification_attempts", 0) + 1
        try:
            return engine.classify_batch(paths, policy_set, contact_cell_px=contact_cell_px)
        except (ResponseStructureError, ScoringResponseError, ScoringError) as exc:
            last_exc = exc
        except Exception:
            # Transport/auth/provider errors already have provider-level retry
            # semantics. Repeating the whole scoring call here would only
            # multiply API calls without improving the image batch.
            raise
    if (
        adaptive_split
        and last_exc is not None
        and len(paths) > 1
        and isinstance(last_exc, (ResponseStructureError, ScoringResponseError, ScoringError))
    ):
        stats["adaptive_split_count"] = stats.get("adaptive_split_count", 0) + 1
        left_count = (len(paths) + 1) // 2
        left = _classify_small_chunk(
            engine,
            paths[:left_count],
            policy_set,
            batch_attempts=1,
            adaptive_split=adaptive_split,
            contact_cell_px=contact_cell_px,
            stats=stats,
        )
        right = _classify_small_chunk(
            engine,
            paths[left_count:],
            policy_set,
            batch_attempts=1,
            adaptive_split=adaptive_split,
            contact_cell_px=contact_cell_px,
            stats=stats,
        ) if paths[left_count:] else []
        return left + right
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("图片分类失败，但没有可用错误信息。")


def classify_images(
    theme_package: str,
    images: list[str],
    *,
    provider: ProviderName = "auto",
    model_id: str = "",
    base_url: str = "",
    api_key_env: str = "",
    timeout: int = 120,
    max_attempts: int = 2,
    batch_size: BatchSizeArg = "auto",
    detail: DetailLevel = "auto",
    batch_attempts: int = 2,
    adaptive_split: bool = True,
) -> dict[str, Any]:
    """Classify a small list of local images with cached Policy reuse and adaptive fallback."""
    if not images:
        raise ValueError("images 不能为空。")
    paths = [Path(value).expanduser().resolve() for value in images]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise ValueError(f"图片不存在：{missing}")

    package_probe = load_theme_package(theme_package)
    config = _provider_config(
        provider=provider,
        model_id=model_id,
        base_url=base_url,
        api_key_env=api_key_env,
        timeout=timeout,
        max_attempts=max_attempts,
    )
    engine = build_engine(config)
    try:
        package_summary, policy_set, cache_key, cache_hit = _analyze_with_engine(
            engine, theme_package, cache_namespace=_cache_namespace(config)
        )
    except Exception as exc:
        planned_batches = math.ceil(len(paths) / max(1, int(batch_size) if str(batch_size).isdigit() else 4))
        report = _api_call_report(
            engine,
            planned_minimum_this_call=package_probe.theme_count + planned_batches,
            planned_minimum_without_reuse=package_probe.theme_count + planned_batches,
        )
        raise _attach_api_calls_to_exception(exc, report)
    plan = resolve_batch_plan(
        model_id=engine.model_id,
        theme_count=int(package_summary["theme_count"]),
        requested=batch_size,
        detail=detail,
    )
    resolved_batch_size = int(plan["batch_size"])
    stats: dict[str, int] = {"adaptive_split_count": 0, "classification_attempts": 0}
    rows: list[dict[str, Any]] = []
    for start in range(0, len(paths), resolved_batch_size):
        chunk_paths = paths[start:start + resolved_batch_size]
        try:
            chunk_rows = _classify_small_chunk(
                engine,
                chunk_paths,
                policy_set,
                batch_attempts=batch_attempts,
                adaptive_split=adaptive_split,
                contact_cell_px=int(plan.get("contact_cell_px") or 660),
                stats=stats,
            )
        except Exception as exc:
            theme_count = int(package_summary.get("theme_count") or 0)
            planned_batches = math.ceil(len(paths) / resolved_batch_size)
            report = _api_call_report(
                engine,
                planned_minimum_this_call=(0 if cache_hit else theme_count) + planned_batches,
                planned_minimum_without_reuse=theme_count + planned_batches,
                minimum_calls_avoided=theme_count if cache_hit else 0,
                policy_cache_hit=cache_hit,
                adaptive_split_count=stats["adaptive_split_count"],
            )
            raise _attach_api_calls_to_exception(exc, report)
        for local_index, row in enumerate(chunk_rows):
            source = chunk_paths[local_index]
            out = dict(row)
            out["source_path"] = str(source)
            out["source_name"] = source.name
            out["original_index"] = start + local_index + 1
            out.pop("index", None)
            out.pop("model_response", None)
            out.pop("format_repair_response", None)
            rows.append(out)
    rows = attach_theme_names(rows, policy_set)
    ranked = rank_by_theme(rows, policy_set)
    theme_count = int(package_summary.get("theme_count") or 0)
    planned_batches = math.ceil(len(paths) / resolved_batch_size)
    return {
        "ok": True,
        "provider": _runtime_provider(config),
        "model_id": engine.model_id,
        "theme_package": package_summary,
        "policy_version": policy_set.get("policy_version", ""),
        "cache_key": cache_key,
        "policy_cache_hit": cache_hit,
        "batch_plan": plan,
        "image_count": len(paths),
        "results": rows,
        "ranked_by_theme": ranked,
        "api_calls": _api_call_report(
            engine,
            planned_minimum_this_call=(0 if cache_hit else theme_count) + planned_batches,
            planned_minimum_without_reuse=theme_count + planned_batches,
            minimum_calls_avoided=theme_count if cache_hit else 0,
            policy_cache_hit=cache_hit,
            adaptive_split_count=stats["adaptive_split_count"],
        ),
    }


def classify_directory(
    theme_package: str,
    input_path: str,
    output_dir: str,
    *,
    provider: ProviderName = "auto",
    model_id: str = "",
    base_url: str = "",
    api_key_env: str = "",
    timeout: int = 120,
    max_attempts: int = 2,
    batch_size: BatchSizeArg = "auto",
    detail: DetailLevel = "auto",
    recursive: bool = True,
    reference_attempts: int = 2,
    batch_attempts: int = 2,
    adaptive_split: bool = True,
    create_zip: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run a complete directory workflow and reuse a cached Frozen Policy when available."""
    config = _provider_config(
        provider=provider,
        model_id=model_id,
        base_url=base_url,
        api_key_env=api_key_env,
        timeout=timeout,
        max_attempts=max_attempts,
    )
    engine = build_engine(config)
    package = load_theme_package(theme_package)
    cache_key = _cache_key_for(package.signature, config, engine.model_id)
    cached = POLICY_CACHE.get(cache_key)
    initial_policy_set = cached.policy_set if cached is not None else None
    if overwrite:
        clear_output_dir(output_dir)
    runner = BatchClassificationRunner(
        engine,
        theme_package=package,
        input_path=input_path,
        output_dir=output_dir,
        recursive=recursive,
        batch_size=batch_size,
        detail=detail,
        reference_attempts=reference_attempts,
        batch_attempts=batch_attempts,
        adaptive_split=adaptive_split,
        create_zip=create_zip,
        initial_policy_set=initial_policy_set,
    )
    plan = runner.planned_min_api_calls(resume=False)
    planned_without_reuse = package.theme_count + runner.total_batches
    try:
        result = runner.run(resume=False)
    except Exception as exc:
        report = _api_call_report(
            engine,
            planned_minimum_this_call=int(plan.get("total") or 0),
            planned_minimum_without_reuse=planned_without_reuse,
            minimum_calls_avoided=package.theme_count if cached is not None else 0,
            policy_cache_hit=cached is not None,
        )
        raise _attach_api_calls_to_exception(exc, report)
    policy_set = result["policy_set"]
    if cached is None:
        POLICY_CACHE.put(CachedPolicy(
            key=cache_key,
            theme_signature=package.signature,
            provider=_cache_namespace(config),
            model_id=engine.model_id,
            policy_set=policy_set,
        ))
    export = result["export"]
    adaptive_history = load_checkpoint(runner.checkpoint_file).get("adaptive_history") or []
    return {
        "ok": True,
        "provider": _runtime_provider(config),
        "model_id": engine.model_id,
        "theme_package": result["theme_package"],
        "image_count": len(runner.images),
        "batch_plan": result["batch_plan"],
        "planned_min_api_calls": plan,
        "policy_version": policy_set.get("policy_version", ""),
        "policy_cache_hit": cached is not None,
        "cache_key": cache_key,
        "counts": export.get("counts", {}),
        "csv_path": export.get("csv_path", ""),
        "result_json_path": export.get("result_json_path", ""),
        "policy_json_path": export.get("policy_json_path", ""),
        "zip_path": export.get("zip_path", ""),
        "output_dir": export.get("output_dir", str(Path(output_dir).expanduser().resolve())),
        "checkpoint": result.get("checkpoint", ""),
        "api_calls": _api_call_report(
            engine,
            planned_minimum_this_call=int(plan.get("total") or 0),
            planned_minimum_without_reuse=planned_without_reuse,
            minimum_calls_avoided=package.theme_count if cached is not None else 0,
            policy_cache_hit=cached is not None,
            adaptive_split_count=len(adaptive_history),
        ),
    }


def resume_classification(
    output_dir: str,
    *,
    provider: ProviderName = "auto",
    base_url: str = "",
    api_key_env: str = "",
    timeout: int = 120,
    max_attempts: int = 2,
    reference_attempts: int = 2,
    batch_attempts: int = 2,
    adaptive_split: bool = True,
    create_zip: bool = True,
    recursive: bool = True,
) -> dict[str, Any]:
    """Resume an interrupted classification and inject an MCP-cached Policy when safe."""
    out = Path(output_dir).expanduser().resolve()
    cp = checkpoint_path(out)
    state = load_checkpoint(cp)
    theme_package = str(state.get("theme_package_path") or "").strip()
    input_path = str(state.get("input_path") or "").strip()
    model_id = str(state.get("model_id") or "").strip()
    batch_plan = state.get("batch_plan") or {}
    if not theme_package or not input_path or not model_id:
        raise ValueError("checkpoint 缺少 theme_package_path / input_path / model_id，无法安全恢复。")
    batch_size = int(batch_plan.get("batch_size") or 4)
    detail = str(batch_plan.get("detail") or "auto")

    config = _provider_config(
        provider=provider,
        model_id=model_id,
        base_url=base_url,
        api_key_env=api_key_env,
        timeout=timeout,
        max_attempts=max_attempts,
    )
    engine = build_engine(config)
    package = load_theme_package(theme_package)
    cache_key = _cache_key_for(package.signature, config, engine.model_id)
    cached = POLICY_CACHE.get(cache_key)
    cache_injected = False

    if not state.get("policy_set") and cached is not None:
        validate_frozen_policy_set(cached.policy_set)
        state["policy_set"] = _clean_policy_set(cached.policy_set)
        state["reference_errors"] = {}
        state["status"] = "policies_frozen"
        state["last_error"] = ""
        save_checkpoint(cp, state)
        cache_injected = True
    elif state.get("policy_set") and cached is None:
        policy_set = validate_frozen_policy_set(state["policy_set"])
        POLICY_CACHE.put(CachedPolicy(
            key=cache_key,
            theme_signature=package.signature,
            provider=_cache_namespace(config),
            model_id=engine.model_id,
            policy_set=state["policy_set"],
        ))

    runner = BatchClassificationRunner(
        engine,
        theme_package=package,
        input_path=input_path,
        output_dir=out,
        recursive=recursive,
        batch_size=batch_size,
        detail=detail if detail in {"auto", "fine", "normal", "coarse"} else "auto",
        reference_attempts=reference_attempts,
        batch_attempts=batch_attempts,
        adaptive_split=adaptive_split,
        create_zip=create_zip,
        initial_policy_set=cached.policy_set if cached else None,
    )
    fresh_minimum = package.theme_count + runner.total_batches
    plan = runner.planned_min_api_calls(resume=True)
    before_done_themes = len(state.get("theme_drafts") or {})
    before_done_images = int(state.get("completed_images") or len(state.get("results") or []))
    min_avoided_checkpoint = before_done_images // max(1, runner.batch_size)
    if state.get("policy_set"):
        # A frozen Policy Set means all reference-analysis calls are avoided on resume,
        # regardless of whether it came from the checkpoint itself or MCP cache injection.
        min_avoided_checkpoint += package.theme_count
    else:
        min_avoided_checkpoint += before_done_themes
    try:
        result = runner.run(resume=True)
    except Exception as exc:
        report = _api_call_report(
            engine,
            planned_minimum_this_call=int(plan.get("total") or 0),
            planned_minimum_without_reuse=fresh_minimum,
            minimum_calls_avoided=max(0, min_avoided_checkpoint),
            policy_cache_hit=cached is not None,
        )
        raise _attach_api_calls_to_exception(exc, report)
    export = result["export"]
    final_state = load_checkpoint(runner.checkpoint_file)
    adaptive_history = final_state.get("adaptive_history") or []
    return {
        "ok": True,
        "resumed": True,
        "provider": _runtime_provider(config),
        "model_id": engine.model_id,
        "theme_package": result["theme_package"],
        "image_count": len(runner.images),
        "batch_plan": result["batch_plan"],
        "planned_min_api_calls_remaining": plan,
        "policy_version": result["policy_set"].get("policy_version", ""),
        "policy_cache_hit": cached is not None,
        "policy_cache_injected_into_checkpoint": cache_injected,
        "cache_key": cache_key,
        "counts": export.get("counts", {}),
        "csv_path": export.get("csv_path", ""),
        "result_json_path": export.get("result_json_path", ""),
        "policy_json_path": export.get("policy_json_path", ""),
        "zip_path": export.get("zip_path", ""),
        "output_dir": export.get("output_dir", str(out)),
        "checkpoint": result.get("checkpoint", str(cp)),
        "api_calls": _api_call_report(
            engine,
            planned_minimum_this_call=int(plan.get("total") or 0),
            planned_minimum_without_reuse=fresh_minimum,
            minimum_calls_avoided=max(0, min_avoided_checkpoint),
            policy_cache_hit=cached is not None,
            adaptive_split_count=len(adaptive_history),
        ),
    }
