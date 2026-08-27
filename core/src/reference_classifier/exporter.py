from __future__ import annotations

import csv
import json
import re
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .exceptions import ReferenceClassifierError
from .ranking import rank_by_theme
from .scoring import validate_frozen_policy_set


class ExportError(ReferenceClassifierError):
    """Raised when classified files cannot be exported."""


_RESERVED_WINDOWS_NAMES = {
    "CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))
}


def safe_folder_name(value: str, fallback: str) -> str:
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(value or "")).strip().rstrip(". ")
    text = re.sub(r"\s+", " ", text)
    if not text:
        text = fallback
    if text.upper() in _RESERVED_WINDOWS_NAMES:
        text = f"_{text}"
    return text[:80]


def _public_result(row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k not in {"model_response", "format_repair_response", "source_path"}}


def _write_csv(path: Path, rows: list[dict], policy_set: dict) -> None:
    validated = validate_frozen_policy_set(policy_set)
    theme_ids = validated["theme_ids"]
    fields = [
        "original_index", "original_path", "original_name", "new_filename", "output_relative_path",
        "best_theme", "best_theme_name", "similarity_score", "confidence",
        "second_theme", "second_theme_name", "second_score", "score_margin",
        "policy_version", "score_contract_version",
    ] + [f"score__{theme_id}" for theme_id in theme_ids]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            data = dict(row)
            score_map = data.get("theme_scores") or {}
            for theme_id in theme_ids:
                data[f"score__{theme_id}"] = score_map.get(theme_id, "")
            writer.writerow(data)


def _zip_outputs(output_dir: Path, files_and_dirs: list[Path], zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for item in files_and_dirs:
            if not item.exists():
                continue
            if item.is_dir():
                rel_dir = item.relative_to(output_dir).as_posix().rstrip("/") + "/"
                archive.writestr(rel_dir, b"")
                for path in sorted(item.rglob("*")):
                    if path.is_file():
                        archive.write(path, path.relative_to(output_dir).as_posix())
            elif item.is_file():
                archive.write(item, item.relative_to(output_dir).as_posix())


def _theme_folders(policy_set: dict) -> tuple[dict[str, str], dict[str, str], dict]:
    validated = validate_frozen_policy_set(policy_set)
    names = {theme["theme_id"]: theme["name"] for theme in validated["themes"]}
    used_folders: set[str] = set()
    folders: dict[str, str] = {}
    for theme_id in validated["theme_ids"]:
        base = safe_folder_name(names[theme_id], theme_id)
        candidate = base
        counter = 2
        while candidate.casefold() in used_folders:
            candidate = f"{base}_{counter}"
            counter += 1
        used_folders.add(candidate.casefold())
        folders[theme_id] = candidate
    return names, folders, validated


def _export_to_directory(
    *,
    export_root: Path,
    results: list[dict],
    policy_set: dict,
    run_metadata: dict[str, Any],
    schema_version: str,
) -> dict[str, Any]:
    export_root.mkdir(parents=True, exist_ok=True)
    names, folders, validated = _theme_folders(policy_set)
    ranked = rank_by_theme(results, policy_set)

    enriched_by_index: dict[int, dict] = {}
    for row in results:
        enriched_by_index[int(row.get("original_index") or 0)] = _public_result(dict(row))

    for theme_id in validated["theme_ids"]:
        target_dir = export_root / folders[theme_id]
        target_dir.mkdir(parents=True, exist_ok=True)
        for rank, row in enumerate(ranked.get(theme_id, []), start=1):
            source = Path(str(row.get("source_path") or ""))
            if not source.is_file():
                raise ExportError(f"导出时找不到原始图片：{source}")
            suffix = source.suffix.casefold() or ".jpg"
            new_name = f"{rank:04d}{suffix}"
            target = target_dir / new_name
            shutil.copy2(source, target)
            key = int(row.get("original_index") or 0)
            current = enriched_by_index[key]
            current["rank"] = rank
            current["new_filename"] = new_name
            current["output_relative_path"] = target.relative_to(export_root).as_posix()
            current.setdefault("original_name", row.get("source_name") or source.name)

    exported_rows = [enriched_by_index[key] for key in sorted(enriched_by_index)]
    csv_path = export_root / "ranking_report.csv"
    _write_csv(csv_path, exported_rows, policy_set)

    policy_path = export_root / "classification_policy.json"
    policy_path.write_text(json.dumps(policy_set, ensure_ascii=False, indent=2), encoding="utf-8")

    counts = {theme_id: len(ranked.get(theme_id, [])) for theme_id in validated["theme_ids"]}
    result_payload = {
        "schema_version": schema_version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run": run_metadata,
        "policy_version": validated["policy_version"],
        "theme_folders": {theme_id: folders[theme_id] for theme_id in validated["theme_ids"]},
        "counts": counts,
        "results": exported_rows,
    }
    result_path = export_root / "classification_result.json"
    result_path.write_text(json.dumps(result_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "output_dir": str(export_root),
        "csv_path": str(csv_path),
        "result_json_path": str(result_path),
        "policy_json_path": str(policy_path),
        "theme_folders": folders,
        "counts": counts,
        "results": exported_rows,
    }


def cleanup_partial_outputs(output_dir: str | Path) -> None:
    output = Path(output_dir).expanduser().resolve()
    partial_dir = output / "partial"
    partial_zip = output / "partial_classification_output.zip"
    if partial_dir.exists():
        shutil.rmtree(partial_dir)
    if partial_zip.exists():
        partial_zip.unlink()


def export_partial_classification_results(
    *,
    output_dir: str | Path,
    results: list[dict],
    policy_set: dict,
    run_metadata: dict[str, Any],
    checkpoint_file: str | Path | None = None,
    create_zip: bool = True,
) -> dict[str, Any]:
    """Export all successfully classified images without marking the run complete.

    Partial output is isolated under ``output/partial`` so it cannot be confused
    with a final complete export. Re-running after another interruption replaces
    the previous partial snapshot with the newest completed set.
    """
    if not results:
        raise ExportError("没有已完成的分类结果，无法生成部分结果包。")

    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    partial_root = output / "partial"
    if partial_root.exists():
        shutil.rmtree(partial_root)
    partial_root.mkdir(parents=True, exist_ok=True)
    payload = _export_to_directory(
        export_root=partial_root,
        results=results,
        policy_set=policy_set,
        run_metadata={**run_metadata, "partial": True},
        schema_version="reference-classification-partial-result-v1",
    )

    checkpoint_copy = partial_root / "recovery_checkpoint.json"
    source_checkpoint = Path(checkpoint_file).expanduser().resolve() if checkpoint_file else None
    if source_checkpoint and source_checkpoint.is_file():
        shutil.copy2(source_checkpoint, checkpoint_copy)

    zip_path = output / "partial_classification_output.zip"
    if create_zip:
        _zip_outputs(partial_root, list(partial_root.iterdir()), zip_path)

    payload.update({
        "partial": True,
        "zip_path": str(zip_path) if create_zip else "",
        "checkpoint_copy": str(checkpoint_copy) if checkpoint_copy.is_file() else "",
    })
    return payload


def export_classification_results(
    *,
    output_dir: str | Path,
    results: list[dict],
    policy_set: dict,
    run_metadata: dict[str, Any],
    create_zip: bool = True,
) -> dict[str, Any]:
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    # Final completion supersedes any earlier interrupted snapshot.
    cleanup_partial_outputs(output)

    # Clear only final outputs owned by this exporter. Preserve checkpoint data.
    names, folders, _ = _theme_folders(policy_set)
    managed_files = [
        output / "ranking_report.csv",
        output / "classification_result.json",
        output / "classification_policy.json",
        output / "classification_output.zip",
    ]
    for path in managed_files:
        if path.exists():
            path.unlink()
    for folder in folders.values():
        path = output / folder
        if path.exists():
            shutil.rmtree(path)

    payload = _export_to_directory(
        export_root=output,
        results=results,
        policy_set=policy_set,
        run_metadata={**run_metadata, "partial": False},
        schema_version="reference-classification-result-v1",
    )

    zip_path = output / "classification_output.zip"
    if create_zip:
        zip_items = [output / folders[theme_id] for theme_id in folders] + [
            output / "ranking_report.csv",
            output / "classification_result.json",
            output / "classification_policy.json",
        ]
        _zip_outputs(output, zip_items, zip_path)

    payload["zip_path"] = str(zip_path) if create_zip else ""
    return payload
