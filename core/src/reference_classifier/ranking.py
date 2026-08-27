from __future__ import annotations

import csv
import io
from collections import defaultdict
from typing import Iterable

from .scoring import validate_frozen_policy_set


def attach_theme_names(results: list[dict], policy_set: dict) -> list[dict]:
    validated = validate_frozen_policy_set(policy_set)
    names = {theme["theme_id"]: theme["name"] for theme in validated["themes"]}
    enriched = []
    for item in results:
        row = dict(item)
        row["best_theme_name"] = names.get(row.get("best_theme"), row.get("best_theme", ""))
        second = row.get("second_theme")
        row["second_theme_name"] = names.get(second, second) if second else None
        enriched.append(row)
    return enriched


def rank_by_theme(results: Iterable[dict], policy_set: dict) -> dict[str, list[dict]]:
    """Stable ranking: similarity DESC, confidence DESC, original_index ASC."""
    validated = validate_frozen_policy_set(policy_set)
    theme_ids = validated["theme_ids"]
    groups: dict[str, list[dict]] = defaultdict(list)
    for item in results:
        theme_id = item.get("best_theme")
        if theme_id in theme_ids:
            groups[theme_id].append(dict(item))
    ranked: dict[str, list[dict]] = {}
    for theme_id in theme_ids:
        rows = groups.get(theme_id, [])
        rows.sort(key=lambda row: (
            -float(row.get("similarity_score") or 0),
            -float(row.get("confidence") or 0),
            int(row.get("original_index") or row.get("index") or 0),
        ))
        for rank, row in enumerate(rows, start=1):
            row["rank"] = rank
        ranked[theme_id] = rows
    return ranked


def ranking_report_csv(results: list[dict], policy_set: dict) -> str:
    validated = validate_frozen_policy_set(policy_set)
    names = {theme["theme_id"]: theme["name"] for theme in validated["themes"]}
    theme_ids = validated["theme_ids"]
    output = io.StringIO(newline="")
    fields = [
        "original_index", "source_name", "best_theme", "best_theme_name",
        "similarity_score", "confidence", "second_theme", "second_theme_name",
        "second_score", "score_margin", "policy_version", "score_contract_version",
    ] + [f"score__{theme_id}" for theme_id in theme_ids]
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for item in results:
        score_map = item.get("theme_scores") or {}
        row = {
            **item,
            "best_theme_name": names.get(item.get("best_theme"), item.get("best_theme", "")),
            "second_theme_name": names.get(item.get("second_theme"), item.get("second_theme")) if item.get("second_theme") else "",
        }
        for theme_id in theme_ids:
            row[f"score__{theme_id}"] = score_map.get(theme_id, "")
        writer.writerow(row)
    return output.getvalue()
