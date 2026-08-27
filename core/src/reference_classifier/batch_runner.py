from __future__ import annotations

import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .batching import resolve_batch_plan
from .checkpoint import CheckpointError, checkpoint_path, load_checkpoint, save_checkpoint, validate_checkpoint
from .engine import ReferenceClassifier
from .exceptions import ReferenceClassifierError, ResponseStructureError, ScoringError, ScoringResponseError
from .exporter import export_classification_results, export_partial_classification_results
from .input_scanner import input_signature, scan_images
from .ranking import attach_theme_names
from .response import response_shape_hint
from .scoring import validate_frozen_policy_set
from .theme_package import ThemePackage, load_theme_package


class BatchRunError(ReferenceClassifierError):
    """Raised when a batch classification run cannot safely continue."""


ProgressCallback = Callable[[dict[str, Any]], None]


def _emit(callback: ProgressCallback | None, event: str, **payload: Any) -> None:
    if callback:
        callback({"event": event, **payload})


def _clean_theme_draft(theme: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in theme.items() if k not in {"model_response"}}


def _clean_result(row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k not in {"model_response", "format_repair_response"}}


class BatchClassificationRunner:
    """Run a complete theme-package -> classify directory -> export workflow.

    Successful reference analyses and image batches are checkpointed after every
    step. A resume never re-analyzes already successful references and never
    re-scores completed image batches.
    """

    def __init__(
        self,
        engine: ReferenceClassifier,
        *,
        theme_package: str | Path | ThemePackage,
        input_path: str | Path,
        output_dir: str | Path,
        recursive: bool = True,
        batch_size: str | int = "auto",
        detail: str = "auto",
        reference_attempts: int = 2,
        batch_attempts: int = 2,
        create_zip: bool = True,
        adaptive_split: bool = True,
        progress_callback: ProgressCallback | None = None,
        initial_policy_set: dict[str, Any] | None = None,
    ) -> None:
        self.engine = engine
        self.theme_package = (
            theme_package if isinstance(theme_package, ThemePackage) else load_theme_package(theme_package)
        )
        self.input_path = Path(input_path).expanduser().resolve()
        self.output_dir = Path(output_dir).expanduser().resolve()
        if self.input_path.is_dir() and (self.output_dir == self.input_path or self.output_dir.is_relative_to(self.input_path)):
            raise BatchRunError("输出目录不能位于待分类图片目录内部，否则恢复扫描时会把导出图片再次当成输入。")
        self.recursive = bool(recursive)
        self.reference_attempts = max(1, int(reference_attempts))
        self.batch_attempts = max(1, int(batch_attempts))
        self.create_zip = bool(create_zip)
        self.adaptive_split = bool(adaptive_split)
        self.progress_callback = progress_callback

        self.images = scan_images(self.input_path, recursive=self.recursive)
        self.input_signature = input_signature(self.images)
        self.batch_plan = resolve_batch_plan(
            model_id=self.engine.model_id,
            theme_count=self.theme_package.theme_count,
            requested=batch_size,
            detail=detail,
        )
        self.batch_size = int(self.batch_plan["batch_size"])
        self.total_batches = math.ceil(len(self.images) / self.batch_size)
        self.checkpoint_file = checkpoint_path(self.output_dir)
        self.initial_policy_set = self._validate_initial_policy_set(initial_policy_set)

    def _validate_initial_policy_set(self, policy_set: dict[str, Any] | None) -> dict[str, Any] | None:
        if not policy_set:
            return None
        validated = validate_frozen_policy_set(policy_set)
        if validated["model_id"] != self.engine.model_id:
            raise BatchRunError(
                f"缓存 Policy Set 模型 {validated['model_id']} 与当前模型 {self.engine.model_id} 不一致。"
            )
        expected_ids = [definition.theme_id for definition in self.theme_package.themes]
        actual_ids = list(validated["theme_ids"])
        if actual_ids != expected_ids:
            raise BatchRunError("缓存 Policy Set 的主题 ID/顺序与当前主题包不一致，拒绝复用。")
        expected_names = [definition.name for definition in self.theme_package.themes]
        actual_names = [theme["name"] for theme in validated["themes"]]
        if actual_names != expected_names:
            raise BatchRunError("缓存 Policy Set 的主题名称与当前主题包不一致，拒绝复用。")
        # JSON round-trip gives the runner its own immutable-enough copy and
        # prevents callers from mutating a live checkpoint policy object.
        return json.loads(json.dumps(policy_set, ensure_ascii=False, default=str))

    def planned_min_api_calls(self, *, resume: bool = False) -> dict[str, int]:
        reference_calls = 0 if self.initial_policy_set else self.theme_package.theme_count
        image_batch_calls = self.total_batches
        if resume and self.checkpoint_file.is_file():
            try:
                state = load_checkpoint(self.checkpoint_file)
                done_themes = len(state.get("theme_drafts") or {})
                done_images = len(state.get("results") or [])
                reference_calls = (
                    0 if state.get("policy_set")
                    else max(0, self.theme_package.theme_count - done_themes)
                )
                image_batch_calls = math.ceil(max(0, len(self.images) - done_images) / self.batch_size)
            except Exception:
                pass
        return {
            "reference_calls": reference_calls,
            "image_batch_calls": image_batch_calls,
            "total": reference_calls + image_batch_calls,
        }


    def _run_metadata(self, *, partial: bool = False, error: str = "") -> dict[str, Any]:
        return {
            "theme_package": self.theme_package.summary(),
            "input_path": str(self.input_path),
            "input_signature": self.input_signature,
            "image_count": len(self.images),
            "model_id": self.engine.model_id,
            "batch_plan": self.batch_plan,
            "total_batches": self.total_batches,
            "adaptive_split": self.adaptive_split,
            "partial": bool(partial),
            "error": str(error or ""),
        }

    def _export_partial_snapshot(self, state: dict[str, Any], *, error: str) -> dict[str, Any] | None:
        results = list(state.get("results") or [])
        policy_set = state.get("policy_set")
        if not results or not policy_set:
            return None
        try:
            partial = export_partial_classification_results(
                output_dir=self.output_dir,
                results=results,
                policy_set=policy_set,
                run_metadata={
                    **self._run_metadata(partial=True, error=error),
                    "completed_images": len(results),
                    "total_images": len(self.images),
                    "completed_batches": int(state.get("completed_batches") or 0),
                },
                checkpoint_file=self.checkpoint_file,
                create_zip=True,
            )
            state["partial_export"] = {k: v for k, v in partial.items() if k != "results"}
            state["partial_export_error"] = ""
            save_checkpoint(self.checkpoint_file, state)
            _emit(
                self.progress_callback,
                "partial_export_completed",
                completed_images=len(results),
                total_images=len(self.images),
                zip_path=partial.get("zip_path", ""),
                output_dir=partial.get("output_dir", ""),
            )
            return partial
        except Exception as export_exc:
            state["partial_export_error"] = str(export_exc)
            save_checkpoint(self.checkpoint_file, state)
            _emit(
                self.progress_callback,
                "partial_export_failed",
                completed_images=len(results),
                total_images=len(self.images),
                error=str(export_exc),
            )
            return None

    def _initial_state(self) -> dict[str, Any]:
        return {
            "theme_package_signature": self.theme_package.signature,
            "theme_package_path": str(self.theme_package.path),
            "input_signature": self.input_signature,
            "input_path": str(self.input_path),
            "model_id": self.engine.model_id,
            "batch_plan": self.batch_plan,
            "theme_drafts": {},
            "reference_errors": {},
            "policy_set": self.initial_policy_set,
            "results": [],
            "completed_images": 0,
            "completed_batches": 0,
            "total_images": len(self.images),
            "total_batches": self.total_batches,
            "adaptive_split": self.adaptive_split,
            "adaptive_history": [],
            "status": "policies_frozen" if self.initial_policy_set else "initialized",
            "last_error": "",
        }

    def _prepare_state(self, *, resume: bool) -> dict[str, Any]:
        if resume:
            state = load_checkpoint(self.checkpoint_file)
            validate_checkpoint(
                state,
                theme_package_signature=self.theme_package.signature,
                input_signature=self.input_signature,
                model_id=self.engine.model_id,
                batch_size=self.batch_size,
            )
            results = state.get("results") or []
            if not isinstance(results, list):
                raise CheckpointError("断点 results 格式无效。")
            completed_images = int(state.get("completed_images") or len(results))
            if completed_images != len(results) or not 0 <= completed_images <= len(self.images):
                raise CheckpointError("断点 completed_images 与结果数量不一致。")
            state["status"] = "resuming"
            state["last_error"] = ""
            save_checkpoint(self.checkpoint_file, state)
            return state

        if self.output_dir.exists() and any(self.output_dir.iterdir()):
            raise BatchRunError(
                f"输出目录不是空目录：{self.output_dir}\n"
                "为避免覆盖已有结果，请换一个输出目录；如果这是中断任务，请使用 --resume；"
                "如确认要清空，请在 CLI 使用 --overwrite。"
            )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        state = self._initial_state()
        save_checkpoint(self.checkpoint_file, state)
        return state

    def _analyze_references(self, state: dict[str, Any]) -> dict[str, Any]:
        if state.get("policy_set"):
            validated = validate_frozen_policy_set(state["policy_set"])
            _emit(
                self.progress_callback,
                "policy_set_reused",
                policy_version=validated["policy_version"],
                theme_count=len(validated["themes"]),
            )
            return state

        drafts: dict[str, dict] = dict(state.get("theme_drafts") or {})
        errors: dict[str, str] = dict(state.get("reference_errors") or {})
        total = self.theme_package.theme_count

        for position, definition in enumerate(self.theme_package.themes, start=1):
            if definition.theme_id in drafts:
                _emit(
                    self.progress_callback,
                    "reference_skipped",
                    index=position,
                    total=total,
                    theme_id=definition.theme_id,
                    name=definition.name,
                )
                continue

            last_error = ""
            for attempt in range(1, self.reference_attempts + 1):
                _emit(
                    self.progress_callback,
                    "reference_started",
                    index=position,
                    total=total,
                    attempt=attempt,
                    theme_id=definition.theme_id,
                    name=definition.name,
                )
                try:
                    draft = self.engine.analyze_reference(**definition.as_engine_input())
                    drafts[definition.theme_id] = _clean_theme_draft(draft)
                    errors.pop(definition.theme_id, None)
                    state.update({
                        "theme_drafts": drafts,
                        "reference_errors": errors,
                        "status": "analyzing_references",
                        "last_error": "",
                    })
                    save_checkpoint(self.checkpoint_file, state)
                    _emit(
                        self.progress_callback,
                        "reference_completed",
                        index=position,
                        total=total,
                        theme_id=definition.theme_id,
                        name=definition.name,
                        repaired=bool(draft.get("repaired")),
                    )
                    last_error = ""
                    break
                except Exception as exc:
                    last_error = str(exc)
                    _emit(
                        self.progress_callback,
                        "reference_attempt_failed",
                        index=position,
                        total=total,
                        attempt=attempt,
                        theme_id=definition.theme_id,
                        name=definition.name,
                        error=last_error,
                    )
            if last_error:
                errors[definition.theme_id] = last_error
                state.update({
                    "theme_drafts": drafts,
                    "reference_errors": errors,
                    "status": "interrupted",
                    "last_error": f"参考主题“{definition.name}”分析失败：{last_error}",
                })
                save_checkpoint(self.checkpoint_file, state)
                raise BatchRunError(
                    f"参考主题“{definition.name}”连续 {self.reference_attempts} 次分析失败：{last_error}\n"
                    "已成功分析的主题已写入断点；修复问题后使用 --resume，只会重试未成功主题。"
                )

        ordered = [drafts[definition.theme_id] for definition in self.theme_package.themes]
        policy_set = self.engine.freeze(ordered)
        state.update({
            "theme_drafts": drafts,
            "reference_errors": {},
            "policy_set": policy_set,
            "status": "policies_frozen",
            "last_error": "",
        })
        save_checkpoint(self.checkpoint_file, state)
        _emit(
            self.progress_callback,
            "policy_set_frozen",
            policy_version=policy_set["policy_version"],
            theme_count=len(ordered),
        )
        return state

    def _failure_dir(self) -> Path:
        path = self.output_dir / ".reference-classifier" / "failures"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _save_failure_diagnostic(
        self,
        *,
        exc: Exception,
        batch_number: int,
        batch_items: list,
        attempt: int,
        subbatch: str = "",
    ) -> str:
        response_data = getattr(exc, "response_data", None)
        repair_response_data = getattr(exc, "repair_response_data", None)
        response_text = getattr(exc, "response_text", "")
        repair_response_text = getattr(exc, "repair_response_text", "")
        # Only persist diagnostics when there is a model/API payload worth inspecting.
        if response_data is None and repair_response_data is None and not response_text and not repair_response_text:
            return ""
        start_image = (batch_items[0].index + 1) if batch_items else 0
        tag = f"batch_{batch_number:03d}_start_{start_image:04d}_n{len(batch_items):02d}"
        if subbatch:
            tag += f"_sub_{subbatch}"
        tag += f"_attempt_{attempt}"
        path = self._failure_dir() / f"{tag}_response.json"
        payload = {
            "schema_version": "reference-classifier-failure-v1",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model_id": self.engine.model_id,
            "batch": batch_number,
            "subbatch": subbatch,
            "attempt": attempt,
            "start_image": start_image,
            "image_count": len(batch_items),
            "images": [item.relative_path for item in batch_items],
            "policy_version": (getattr(self, "_active_policy_set", {}) or {}).get("policy_version", ""),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "response_shape": response_shape_hint(response_data) if response_data is not None else "",
            "response": response_data,
            "response_text": response_text,
            "repair_response_shape": response_shape_hint(repair_response_data) if repair_response_data is not None else "",
            "repair_response": repair_response_data,
            "repair_response_text": repair_response_text,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        _emit(
            self.progress_callback,
            "failure_response_saved",
            batch=batch_number,
            subbatch=subbatch,
            attempt=attempt,
            path=str(path),
        )
        return str(path)

    @staticmethod
    def _can_adaptive_split(exc: Exception) -> bool:
        # Transport/auth errors are intentionally not split: smaller image batches
        # cannot fix a network outage and would only consume more API attempts.
        return isinstance(exc, (ResponseStructureError, ScoringResponseError, ScoringError))

    def _commit_chunk(
        self,
        *,
        state: dict[str, Any],
        results: list[dict],
        batch_items: list,
        batch_rows: list[dict],
        batch_number: int,
        subbatch: str = "",
    ) -> None:
        clean_rows: list[dict] = []
        for local_index, row in enumerate(batch_rows):
            item = batch_items[local_index]
            out = _clean_result(row)
            out["original_index"] = item.index
            out["original_path"] = item.relative_path
            out["source_path"] = str(item.path)
            out["source_name"] = item.name
            out.pop("index", None)
            clean_rows.append(out)
        clean_rows = attach_theme_names(clean_rows, state["policy_set"])
        results.extend(clean_rows)
        completed_images = len(results)
        completed_batches = (
            self.total_batches if completed_images == len(self.images) else completed_images // self.batch_size
        )
        history = list(state.get("adaptive_history") or [])
        if subbatch:
            history.append({
                "batch": batch_number,
                "subbatch": subbatch,
                "image_count": len(batch_items),
                "start_image": batch_items[0].index + 1,
                "status": "completed",
            })
        state.update({
            "results": results,
            "completed_images": completed_images,
            "completed_batches": completed_batches,
            "adaptive_history": history,
            "status": "classifying",
            "last_error": "",
        })
        save_checkpoint(self.checkpoint_file, state)
        event = "subbatch_completed" if subbatch else "batch_completed"
        _emit(
            self.progress_callback,
            event,
            batch=batch_number,
            subbatch=subbatch,
            total_batches=self.total_batches,
            image_count=len(batch_items),
            completed_images=completed_images,
            total_images=len(self.images),
        )

    def _process_chunk(
        self,
        *,
        state: dict[str, Any],
        results: list[dict],
        batch_items: list,
        batch_number: int,
        subbatch: str = "",
    ) -> None:
        last_exc: Exception | None = None
        # The nominal batch uses the configured retry count. Once it has already
        # failed and we are in adaptive fallback, each smaller sub-batch gets one
        # attempt before splitting again. This limits runaway API cost.
        attempt_limit = self.batch_attempts if not subbatch else 1
        for attempt in range(1, attempt_limit + 1):
            event = "subbatch_started" if subbatch else "batch_started"
            _emit(
                self.progress_callback,
                event,
                batch=batch_number,
                subbatch=subbatch,
                total_batches=self.total_batches,
                start_image=batch_items[0].index + 1,
                image_count=len(batch_items),
                attempt=attempt,
            )
            try:
                batch_rows = self.engine.classify_batch(
                    [item.path for item in batch_items],
                    state["policy_set"],
                    contact_cell_px=int(self.batch_plan["contact_cell_px"]),
                )
                self._commit_chunk(
                    state=state,
                    results=results,
                    batch_items=batch_items,
                    batch_rows=batch_rows,
                    batch_number=batch_number,
                    subbatch=subbatch,
                )
                return
            except Exception as exc:
                last_exc = exc
                self._save_failure_diagnostic(
                    exc=exc,
                    batch_number=batch_number,
                    batch_items=batch_items,
                    attempt=attempt,
                    subbatch=subbatch,
                )
                event = "subbatch_attempt_failed" if subbatch else "batch_attempt_failed"
                _emit(
                    self.progress_callback,
                    event,
                    batch=batch_number,
                    subbatch=subbatch,
                    total_batches=self.total_batches,
                    attempt=attempt,
                    image_count=len(batch_items),
                    error=str(exc),
                )

        if (
            self.adaptive_split
            and last_exc is not None
            and len(batch_items) > 1
            and self._can_adaptive_split(last_exc)
        ):
            left_count = (len(batch_items) + 1) // 2
            left = batch_items[:left_count]
            right = batch_items[left_count:]
            _emit(
                self.progress_callback,
                "batch_split",
                batch=batch_number,
                subbatch=subbatch,
                original_count=len(batch_items),
                left_count=len(left),
                right_count=len(right),
                error=str(last_exc),
            )
            left_label = f"{subbatch}A" if subbatch else "A"
            right_label = f"{subbatch}B" if subbatch else "B"
            self._process_chunk(
                state=state, results=results, batch_items=left, batch_number=batch_number, subbatch=left_label
            )
            if right:
                self._process_chunk(
                    state=state, results=results, batch_items=right, batch_number=batch_number, subbatch=right_label
                )
            return

        if last_exc is not None:
            raise last_exc
        raise BatchRunError("图片批次处理失败，但没有可用的错误信息。")

    def _classify_images(self, state: dict[str, Any]) -> dict[str, Any]:
        policy_set = state.get("policy_set")
        if not policy_set:
            raise BatchRunError("断点中缺少 Frozen Policy Set。")
        validated = validate_frozen_policy_set(policy_set)
        self._active_policy_set = policy_set
        results: list[dict] = list(state.get("results") or [])
        completed_images = int(state.get("completed_images") or len(results))
        if completed_images != len(results):
            raise BatchRunError("断点 completed_images 与 results 数量不一致。")
        _emit(
            self.progress_callback,
            "classification_started",
            completed_images=completed_images,
            total_images=len(self.images),
            completed_batches=int(state.get("completed_batches") or 0),
            total_batches=self.total_batches,
        )

        while len(results) < len(self.images):
            completed_images = len(results)
            batch_items = self.images[completed_images : completed_images + self.batch_size]
            batch_number = (completed_images // self.batch_size) + 1
            try:
                self._process_chunk(
                    state=state,
                    results=results,
                    batch_items=batch_items,
                    batch_number=batch_number,
                )
            except Exception as exc:
                completed_images = len(results)
                error_message = f"第 {batch_number}/{self.total_batches} 批失败：{exc}"
                state.update({
                    "results": results,
                    "completed_images": completed_images,
                    "completed_batches": (
                        self.total_batches if completed_images == len(self.images) else completed_images // self.batch_size
                    ),
                    "status": "interrupted",
                    "last_error": error_message,
                })
                save_checkpoint(self.checkpoint_file, state)
                partial = self._export_partial_snapshot(state, error=error_message)
                partial_note = ""
                if partial and partial.get("zip_path"):
                    partial_note = f"\n已生成部分结果包：{partial['zip_path']}"
                elif completed_images:
                    partial_note = "\n部分结果导出失败，但断点中的已完成评分仍然保留。"
                diagnostic_note = ""
                failure_dir = self.output_dir / ".reference-classifier" / "failures"
                if failure_dir.is_dir() and any(failure_dir.glob("*.json")):
                    diagnostic_note = f"\n失败原始响应已保存：{failure_dir}"
                raise BatchRunError(
                    f"第 {batch_number}/{self.total_batches} 批在自适应降批量后仍失败：{exc}\n"
                    f"已完成 {completed_images}/{len(self.images)} 张，断点已保存。{partial_note}{diagnostic_note}\n"
                    "修复问题后使用 --resume。"
                ) from exc

        # Ensure the policy metadata remains valid before export.
        if validated["policy_version"] != state["policy_set"].get("policy_version"):
            raise BatchRunError("Policy version 在任务中发生变化，拒绝导出。")
        return state

    def run(self, *, resume: bool = False) -> dict[str, Any]:
        state = self._prepare_state(resume=resume)
        _emit(
            self.progress_callback,
            "run_started",
            resume=resume,
            theme_count=self.theme_package.theme_count,
            image_count=len(self.images),
            total_batches=self.total_batches,
            batch_plan=self.batch_plan,
        )
        try:
            state = self._analyze_references(state)
            state = self._classify_images(state)
            state.update({"status": "exporting", "last_error": ""})
            save_checkpoint(self.checkpoint_file, state)

            run_metadata = self._run_metadata(partial=False)
            export = export_classification_results(
                output_dir=self.output_dir,
                results=state["results"],
                policy_set=state["policy_set"],
                run_metadata=run_metadata,
                create_zip=self.create_zip,
            )
            state.update({
                "status": "completed",
                "last_error": "",
                "export": export,
            })
            save_checkpoint(self.checkpoint_file, state)
            _emit(self.progress_callback, "run_completed", export=export)
            return {
                "ok": True,
                "theme_package": self.theme_package.summary(),
                "input_signature": self.input_signature,
                "batch_plan": self.batch_plan,
                "policy_set": state["policy_set"],
                "results": export["results"],
                "export": export,
                "checkpoint": str(self.checkpoint_file),
            }
        except Exception as exc:
            # Most processing errors are already checkpointed at their exact step.
            if self.checkpoint_file.is_file():
                try:
                    latest = load_checkpoint(self.checkpoint_file)
                    if latest.get("status") not in {"interrupted", "completed"}:
                        latest.update({"status": "interrupted", "last_error": str(exc)})
                        save_checkpoint(self.checkpoint_file, latest)
                except Exception:
                    pass
            raise


def clear_output_dir(output_dir: str | Path) -> None:
    path = Path(output_dir).expanduser().resolve()
    if path.exists():
        shutil.rmtree(path)
