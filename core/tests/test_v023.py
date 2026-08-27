from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from reference_classifier import BatchClassificationRunner, ReferenceClassifier
from reference_classifier.providers.base import VisionProvider
from reference_classifier.providers.openai_compatible import OpenAICompatibleProvider


def completion(obj: dict) -> dict:
    return {"choices": [{"message": {"content": json.dumps(obj, ensure_ascii=False)}}]}


def raw_policy(seed: str) -> dict:
    return {
        "analysis_direction": f"direction {seed}",
        "reference_summary": f"summary {seed}",
        "primary_goal": f"goal {seed}",
        "core_features": [
            {"name": "lighting", "description": "lighting", "weight": 0.4, "positive_signals": ["p1"], "negative_signals": ["n1"]},
            {"name": "composition", "description": "composition", "weight": 0.35, "positive_signals": ["p2"], "negative_signals": ["n2"]},
            {"name": "texture", "description": "texture", "weight": 0.25, "positive_signals": ["p3"], "negative_signals": ["n3"]},
        ],
        "positive_rules": ["positive"],
        "negative_rules": ["negative"],
    }


class SequenceProvider(VisionProvider):
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def chat(self, **kwargs):
        self.calls += 1
        return self.responses.pop(0)


def make_jpg(path: Path, color: str) -> None:
    Image.new("RGB", (320, 240), color).save(path, format="JPEG")


def make_theme_package(path: Path, ref: Path) -> None:
    manifest = {
        "schema_version": "album-theme-v1",
        "app": "test",
        "theme_count": 1,
        "themes": [{
            "theme_id": "theme_001",
            "name": "A",
            "direction_prompt": "",
            "reference": {
                "path": "references/reference_01.jpg",
                "original_name": ref.name,
                "type": "image/jpeg",
                "size": ref.stat().st_size,
            },
        }],
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("theme_config.json", json.dumps(manifest))
        zf.write(ref, "references/reference_01.jpg")


class V023Tests(unittest.TestCase):
    def test_engine_api_call_accounting_by_purpose(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ref = root / "ref.jpg"
            img = root / "img.jpg"
            make_jpg(ref, "gray")
            make_jpg(img, "red")
            provider = SequenceProvider([
                completion(raw_policy("A")),
                completion({"1": {"theme_scores": {"theme_001": 88}}}),
            ])
            engine = ReferenceClassifier(provider, model_id="test/model")
            draft = engine.analyze_reference(theme_id="theme_001", theme_name="A", reference_image=ref)
            policy_set = engine.freeze([draft])
            engine.classify_images([img], policy_set, batch_size=1)
            stats = engine.get_api_call_accounting()
            self.assertEqual(stats["actual_api_calls"]["reference_analysis"], 1)
            self.assertEqual(stats["actual_api_calls"]["classification"], 1)
            self.assertEqual(stats["actual_api_calls"]["total"], 2)
            self.assertEqual(stats["provider_retry_calls"], 0)

    def test_runner_initial_policy_set_skips_reference_analysis(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ref = root / "ref.jpg"
            photos = root / "photos"
            output = root / "output"
            photos.mkdir()
            make_jpg(ref, "gray")
            make_jpg(photos / "a.jpg", "red")
            package = root / "theme.album-theme.zip"
            make_theme_package(package, ref)

            first_provider = SequenceProvider([completion(raw_policy("A"))])
            first_engine = ReferenceClassifier(first_provider, model_id="test/model")
            draft = first_engine.analyze_reference(theme_id="theme_001", theme_name="A", reference_image=ref)
            policy_set = first_engine.freeze([draft])

            second_provider = SequenceProvider([
                completion({"1": {"theme_scores": {"theme_001": 92}}}),
            ])
            second_engine = ReferenceClassifier(second_provider, model_id="test/model")
            runner = BatchClassificationRunner(
                second_engine,
                theme_package=package,
                input_path=photos,
                output_dir=output,
                batch_size=1,
                reference_attempts=1,
                batch_attempts=1,
                initial_policy_set=policy_set,
            )
            plan = runner.planned_min_api_calls()
            self.assertEqual(plan["reference_calls"], 0)
            result = runner.run()
            self.assertTrue(result["ok"])
            self.assertEqual(second_provider.calls, 1)
            checkpoint = json.loads((output / ".reference-classifier" / "checkpoint.json").read_text(encoding="utf-8"))
            self.assertEqual(checkpoint["policy_set"]["policy_version"], policy_set["policy_version"])

    def test_openai_provider_counts_internal_retry_attempts(self):
        class FakeResponse:
            def __init__(self, status_code: int, payload=None, text=""):
                self.status_code = status_code
                self._payload = payload
                self.text = text
                self.ok = 200 <= status_code < 300
            def json(self):
                return self._payload

        provider = OpenAICompatibleProvider(
            api_key="x",
            base_url="https://example.invalid/v1/chat/completions",
            max_attempts=2,
        )
        with patch("reference_classifier.providers.openai_compatible.requests.post", side_effect=[
            FakeResponse(500, text="temporary"),
            FakeResponse(200, payload=completion({"ok": True})),
        ]), patch("reference_classifier.providers.openai_compatible.time.sleep", return_value=None):
            provider.chat(model_id="m", messages=[])
        stats = provider.get_api_call_stats()
        self.assertEqual(stats["request_attempts"], 2)
        self.assertEqual(stats["retry_attempts"], 1)
        self.assertEqual(stats["successful_responses"], 1)
        self.assertEqual(stats["failed_attempts"], 1)


if __name__ == "__main__":
    unittest.main()
