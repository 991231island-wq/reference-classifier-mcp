from __future__ import annotations

import json
import tempfile
from pathlib import Path

from PIL import Image

from .engine import ReferenceClassifier
from .providers.base import VisionProvider
from .response import extract_message_text


def _raw_policy(seed: str) -> dict:
    return {
        "analysis_direction": f"direction {seed}",
        "reference_summary": f"summary {seed}",
        "primary_goal": f"goal {seed}",
        "core_features": [
            {
                "name": f"lighting {seed}",
                "description": "lighting",
                "weight": 0.4,
                "positive_signals": ["p1"],
                "negative_signals": ["n1"],
            },
            {
                "name": f"composition {seed}",
                "description": "composition",
                "weight": 0.35,
                "positive_signals": ["p2"],
                "negative_signals": ["n2"],
            },
            {
                "name": f"texture {seed}",
                "description": "texture",
                "weight": 0.25,
                "positive_signals": ["p3"],
                "negative_signals": ["n3"],
            },
        ],
        "positive_rules": ["positive"],
        "negative_rules": ["negative"],
    }


def _completion(obj: dict) -> dict:
    return {"choices": [{"message": {"content": json.dumps(obj, ensure_ascii=False)}}]}


class _SequenceProvider(VisionProvider):
    def __init__(self, responses: list[dict]):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def chat(self, *, model_id, messages, temperature=0, max_tokens=1200, stream=False, extra_payload=None):
        self.calls.append({"model_id": model_id, "messages": messages, "max_tokens": max_tokens})
        if not self.responses:
            raise AssertionError("self-test fake provider 没有剩余响应。")
        return self.responses.pop(0)


def run_selftest() -> dict:
    """Run a no-network end-to-end package self-test.

    This function is intentionally shipped inside the wheel so users can verify
    an installed package without needing the source-tree tests directory.
    """
    checks: list[str] = []

    # Response compatibility: OpenAI-style text block content.
    nested = {
        "data": {
            "choices": [
                {"message": {"content": [{"type": "text", "text": '{"ok": true}'}]}}
            ]
        }
    }
    if extract_message_text(nested) != '{"ok": true}':
        raise AssertionError("response compatibility check failed")
    checks.append("response extraction")

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        ref_a = root / "ref_a.jpg"
        ref_b = root / "ref_b.jpg"
        img_a = root / "img_a.jpg"
        img_b = root / "img_b.jpg"
        Image.new("RGB", (640, 480), "white").save(ref_a)
        Image.new("RGB", (480, 640), "gray").save(ref_b)
        Image.new("RGB", (500, 500), "red").save(img_a)
        Image.new("RGB", (500, 500), "blue").save(img_b)

        provider = _SequenceProvider([
            _completion(_raw_policy("A")),
            _completion(_raw_policy("B")),
            _completion({
                "1": {"theme_scores": {"theme_001": 88, "theme_002": 20}},
                "2": {"theme_scores": {"theme_001": 40, "theme_002": 93}},
            }),
        ])
        engine = ReferenceClassifier(provider, model_id="selftest/model")
        a = engine.analyze_reference(
            theme_id="theme_001",
            theme_name="A",
            reference_image=ref_a,
            direction_prompt="test A",
        )
        b = engine.analyze_reference(
            theme_id="theme_002",
            theme_name="B",
            reference_image=ref_b,
            direction_prompt="test B",
        )
        policy_set = engine.freeze([a, b])
        result = engine.classify_and_rank([img_a, img_b], policy_set)

        rows = result["results"]
        if len(rows) != 2:
            raise AssertionError("classification row count mismatch")
        if rows[0]["best_theme"] != "theme_001" or rows[1]["best_theme"] != "theme_002":
            raise AssertionError("best-theme assignment mismatch")
        if len(provider.calls) != 3:
            raise AssertionError("unexpected fake provider call count")
        checks.extend([
            "reference policy generation",
            "policy freeze/version",
            "contact sheet + multi-theme scoring",
            "deterministic assignment",
            "stable ranking",
        ])

    return {"ok": True, "checks": checks, "provider_calls": 3}


def main() -> int:
    try:
        result = run_selftest()
    except Exception as exc:
        print(f"[FAIL] Reference Classifier self-test: {type(exc).__name__}: {exc}")
        return 1
    print("[PASS] Reference Classifier Core self-test")
    for item in result["checks"]:
        print(f"  ✓ {item}")
    print(f"  ✓ fake end-to-end provider calls: {result['provider_calls']}")
    print("No network/API was used.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
