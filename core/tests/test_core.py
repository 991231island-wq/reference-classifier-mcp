from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from reference_classifier import (
    ReferenceClassifier,
    SCORING_CONTRACT_VERSION,
    extract_batch_scores,
    finalize_results,
    freeze_policy_set,
    normalize_policy,
    rank_by_theme,
    validate_frozen_policy_set,
)
from reference_classifier.images import make_contact_sheet
from reference_classifier.providers.base import VisionProvider
from reference_classifier.response import extract_message_text
from reference_classifier.selftest import run_selftest


def raw_policy(seed: str) -> dict:
    return {
        "analysis_direction": f"direction {seed}",
        "reference_summary": f"summary {seed}",
        "primary_goal": f"goal {seed}",
        "core_features": [
            {"name": f"lighting {seed}", "description": "lighting", "weight": 0.4, "positive_signals": ["p1"], "negative_signals": ["n1"]},
            {"name": f"composition {seed}", "description": "composition", "weight": 0.35, "positive_signals": ["p2"], "negative_signals": ["n2"]},
            {"name": f"texture {seed}", "description": "texture", "weight": 0.25, "positive_signals": ["p3"], "negative_signals": ["n3"]},
        ],
        "positive_rules": ["positive"],
        "negative_rules": ["negative"],
    }


class SequenceProvider(VisionProvider):
    def __init__(self, responses: list[dict]):
        self.responses = list(responses)
        self.calls = []

    def chat(self, *, model_id, messages, temperature=0, max_tokens=1200, stream=False, extra_payload=None):
        self.calls.append({"model_id": model_id, "messages": messages, "max_tokens": max_tokens})
        if not self.responses:
            raise AssertionError("No fake response left")
        return self.responses.pop(0)


def completion(obj: dict) -> dict:
    return {"choices": [{"message": {"content": json.dumps(obj, ensure_ascii=False)}}]}


class CoreTests(unittest.TestCase):
    def test_nested_response_wrapper(self):
        payload = {"data": {"choices": [{"message": {"content": [{"type": "text", "text": "hello"}]}}]}}
        self.assertEqual(extract_message_text(payload), "hello")


    def test_choices_message_alternate_content_shapes(self):
        payloads = [
            {"id": "x", "object": "chat.completion", "created": 1, "model": "m", "system_fingerprint": None, "choices": [{"message": {"role": "assistant", "content": [{"type": "text", "text": {"value": "hello-a"}}]}}], "usage": {}},
            {"choices": [{"message": [{"type": "text", "text": "hello-b"}]}]},
            {"choices": [{"message": {"role": "assistant", "content": None, "reasoning": "hello-c"}}]},
            {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{"function": {"arguments": "hello-d"}}]}}]},
            {"choices": [{"message": {"role": "assistant", "content": None, "provider_payload": {"mystery_final": "{\"ok\": true}"}}}]},
        ]
        self.assertEqual(extract_message_text(payloads[0]), "hello-a")
        self.assertEqual(extract_message_text(payloads[1]), "hello-b")
        self.assertEqual(extract_message_text(payloads[2]), "hello-c")
        self.assertEqual(extract_message_text(payloads[3]), "hello-d")
        self.assertEqual(extract_message_text(payloads[4]), '{"ok": true}')

    def test_installed_package_selftest(self):
        result = run_selftest()
        self.assertTrue(result["ok"])
        self.assertEqual(result["provider_calls"], 3)

    def test_policy_freeze_and_score_contract(self):
        themes = []
        for i, name in enumerate(["A", "B", "C"], 1):
            policy = normalize_policy(raw_policy(name), theme_name=name, direction_prompt=f"prompt {name}")
            themes.append({
                "theme_id": f"theme_{i:03d}",
                "name": name,
                "reference_image": {"name": f"{name}.jpg", "size": 123, "type": "image/jpeg", "last_modified": 1},
                "direction_prompt": f"prompt {name}",
                "policy": policy,
                "policy_status": "ready",
                "policy_model_id": "test/model",
            })
        policy_set = freeze_policy_set(model_id="test/model", themes=themes)
        validated = validate_frozen_policy_set(policy_set, claimed_policy_version=policy_set["policy_version"])
        self.assertEqual(validated["theme_ids"], ["theme_001", "theme_002", "theme_003"])

        parsed = extract_batch_scores(json.dumps({
            "1": {"theme_scores": {"theme_001": 91, "theme_002": 67, "theme_003": 32}},
            "2": {"theme_scores": {"theme_001": 50, "theme_002": 50, "theme_003": 10}},
        }), image_count=2, theme_ids=validated["theme_ids"])
        final = finalize_results(parsed, theme_ids=validated["theme_ids"], policy_version=policy_set["policy_version"])
        self.assertEqual(final[0]["best_theme"], "theme_001")
        self.assertEqual(final[1]["best_theme"], "theme_001")  # stable tie by frozen theme order
        self.assertTrue(all(row["score_contract_version"] == SCORING_CONTRACT_VERSION for row in final))

    def test_contact_sheet(self):
        with tempfile.TemporaryDirectory() as td:
            paths = []
            for i, size in enumerate([(1200, 600), (600, 1200), (800, 800)], 1):
                p = Path(td) / f"{i}.jpg"
                Image.new("RGB", size, (20 * i, 40 * i, 60 * i)).save(p)
                paths.append(p)
            data_url = make_contact_sheet(paths)
            self.assertTrue(data_url.startswith("data:image/jpeg;base64,"))

    def test_engine_end_to_end_with_fake_provider(self):
        with tempfile.TemporaryDirectory() as td:
            ref1 = Path(td) / "ref1.jpg"
            ref2 = Path(td) / "ref2.jpg"
            a = Path(td) / "a.jpg"
            b = Path(td) / "b.jpg"
            Image.new("RGB", (640, 480), "white").save(ref1)
            Image.new("RGB", (480, 640), "gray").save(ref2)
            Image.new("RGB", (500, 500), "red").save(a)
            Image.new("RGB", (500, 500), "blue").save(b)

            provider = SequenceProvider([
                completion(raw_policy("A")),
                completion(raw_policy("B")),
                completion({
                    "1": {"theme_scores": {"theme_001": 88, "theme_002": 20}},
                    "2": {"theme_scores": {"theme_001": 40, "theme_002": 93}},
                }),
            ])
            engine = ReferenceClassifier(provider, model_id="test/model")
            t1 = engine.analyze_reference(theme_id="theme_001", theme_name="A", reference_image=ref1, direction_prompt="prompt A")
            t2 = engine.analyze_reference(theme_id="theme_002", theme_name="B", reference_image=ref2, direction_prompt="prompt B")
            policy_set = engine.freeze([t1, t2])
            results = engine.classify_images([a, b], policy_set)
            self.assertEqual(results[0]["best_theme"], "theme_001")
            self.assertEqual(results[1]["best_theme"], "theme_002")
            ranked = rank_by_theme(results, policy_set)
            self.assertEqual(ranked["theme_001"][0]["source_name"], "a.jpg")
            self.assertEqual(ranked["theme_002"][0]["source_name"], "b.jpg")
            self.assertEqual(len(provider.calls), 3)


if __name__ == "__main__":
    unittest.main()
