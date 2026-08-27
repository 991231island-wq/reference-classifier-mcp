from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from reference_classifier import BatchClassificationRunner, BatchRunError, ReferenceClassifier
from reference_classifier.providers.base import VisionProvider
from reference_classifier_mcp.cache import POLICY_CACHE
from reference_classifier_mcp import service


def completion(obj):
    return {"choices": [{"message": {"content": json.dumps(obj, ensure_ascii=False)}}]}


def raw_policy(seed="A"):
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


class Provider(VisionProvider):
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
    def chat(self, **kwargs):
        self.calls += 1
        if not self.responses:
            raise AssertionError("No fake response left")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make_image(path: Path, color: str = "gray"):
    Image.new("RGB", (96, 96), color).save(path, format="JPEG")


def make_package(root: Path, theme_count: int = 1) -> Path:
    refs = []
    themes = []
    for idx in range(1, theme_count + 1):
        ref = root / f"ref_{idx}.jpg"
        make_image(ref, ["gray", "white", "black"][idx - 1])
        refs.append(ref)
        themes.append({
            "theme_id": f"theme_{idx:03d}",
            "name": chr(64 + idx),
            "direction_prompt": "",
            "reference": {
                "path": f"references/theme_{idx:03d}.jpg",
                "original_name": ref.name,
                "type": "image/jpeg",
                "last_modified": 0,
            },
        })
    package = root / "theme.album-theme.zip"
    manifest = {
        "schema_version": "album-theme-v1",
        "app": "test",
        "saved_at": "2026-08-27T00:00:00Z",
        "theme_count": theme_count,
        "themes": themes,
    }
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("theme_config.json", json.dumps(manifest))
        for idx, ref in enumerate(refs, 1):
            zf.write(ref, f"references/theme_{idx:03d}.jpg")
    return package


class TestServiceStatic(unittest.TestCase):
    def setUp(self):
        POLICY_CACHE.clear()

    def test_inspect_theme_package_without_api(self):
        with tempfile.TemporaryDirectory() as td:
            package = make_package(Path(td), 1)
            result = service.inspect_theme_package(str(package))
            self.assertTrue(result["ok"])
            self.assertEqual(result["api_calls"]["actual_total"], 0)
            self.assertEqual(result["theme_package"]["theme_count"], 1)

    def test_analyze_then_classify_reuses_policy_cache(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            package = make_package(root, 1)
            a = root / "a.jpg"
            b = root / "b.jpg"
            make_image(a, "red")
            make_image(b, "blue")
            analyze_provider = Provider([completion(raw_policy("A"))])
            classify_provider = Provider([completion({
                "1": {"theme_scores": {"theme_001": 87}},
                "2": {"theme_scores": {"theme_001": 66}},
            })])
            engines = [
                ReferenceClassifier(analyze_provider, model_id="test/model"),
                ReferenceClassifier(classify_provider, model_id="test/model"),
            ]
            with patch.object(service, "build_engine", side_effect=engines):
                analyzed = service.analyze_theme_package(str(package), model_id="test/model")
                self.assertFalse(analyzed["policy_cache_hit"])
                self.assertEqual(analyzed["api_calls"]["actual_total"], 1)
                result = service.classify_images(
                    str(package), [str(a), str(b)], model_id="test/model", batch_size=2
                )
            self.assertTrue(result["ok"])
            self.assertTrue(result["policy_cache_hit"])
            self.assertEqual(result["api_calls"]["actual_total"], 1)
            self.assertEqual(result["api_calls"]["minimum_calls_avoided"], 1)
            self.assertEqual(analyze_provider.calls, 1)
            self.assertEqual(classify_provider.calls, 1)

    def test_classify_images_adaptive_split_after_structural_failure(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            package = make_package(root, 1)
            a = root / "a.jpg"
            b = root / "b.jpg"
            make_image(a, "red")
            make_image(b, "blue")
            analyze_engine = ReferenceClassifier(Provider([completion(raw_policy("A"))]), model_id="test/model")
            malformed = {"choices": {"unexpected": {"foo": "bar"}}}
            classify_provider = Provider([
                malformed,  # 2-image scoring response -> adaptive split
                completion({"1": {"theme_scores": {"theme_001": 91}}}),
                completion({"1": {"theme_scores": {"theme_001": 72}}}),
            ])
            classify_engine = ReferenceClassifier(classify_provider, model_id="test/model")
            with patch.object(service, "build_engine", side_effect=[analyze_engine, classify_engine]):
                service.analyze_theme_package(str(package), model_id="test/model")
                result = service.classify_images(
                    str(package), [str(a), str(b)], model_id="test/model",
                    batch_size=2, batch_attempts=1, adaptive_split=True,
                )
            self.assertTrue(result["ok"])
            self.assertEqual(len(result["results"]), 2)
            self.assertGreaterEqual(result["api_calls"]["adaptive_split_count"], 1)
            self.assertEqual(result["api_calls"]["actual_total"], 3)

    def test_classify_directory_reuses_cached_policy_without_reference_calls(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            package = make_package(root, 1)
            photos = root / "photos"
            output = root / "output"
            photos.mkdir()
            make_image(photos / "a.jpg", "red")
            analyze_engine = ReferenceClassifier(Provider([completion(raw_policy("A"))]), model_id="test/model")
            classify_provider = Provider([completion({"1": {"theme_scores": {"theme_001": 95}}})])
            classify_engine = ReferenceClassifier(classify_provider, model_id="test/model")
            with patch.object(service, "build_engine", side_effect=[analyze_engine, classify_engine]):
                service.analyze_theme_package(str(package), model_id="test/model")
                result = service.classify_directory(
                    str(package), str(photos), str(output), model_id="test/model", batch_size=1,
                    reference_attempts=1, batch_attempts=1,
                )
            self.assertTrue(result["ok"])
            self.assertTrue(result["policy_cache_hit"])
            self.assertEqual(result["planned_min_api_calls"]["reference_calls"], 0)
            self.assertEqual(result["api_calls"]["actual_total"], 1)
            self.assertEqual(classify_provider.calls, 1)
            self.assertTrue((output / "classification_output.zip").is_file())

    def test_resume_injects_cached_policy_into_reference_interrupted_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            package = make_package(root, 2)
            photos = root / "photos"
            output = root / "output"
            photos.mkdir()
            make_image(photos / "a.jpg", "red")

            interrupted_provider = Provider([
                completion(raw_policy("A")),
                RuntimeError("reference B failed"),
            ])
            interrupted_runner = BatchClassificationRunner(
                ReferenceClassifier(interrupted_provider, model_id="test/model"),
                theme_package=package,
                input_path=photos,
                output_dir=output,
                batch_size=1,
                reference_attempts=1,
                batch_attempts=1,
            )
            with self.assertRaises(BatchRunError):
                interrupted_runner.run()

            analyze_engine = ReferenceClassifier(Provider([
                completion(raw_policy("A")), completion(raw_policy("B"))
            ]), model_id="test/model")
            resume_provider = Provider([completion({
                "1": {"theme_scores": {"theme_001": 90, "theme_002": 10}}
            })])
            resume_engine = ReferenceClassifier(resume_provider, model_id="test/model")
            with patch.object(service, "build_engine", side_effect=[analyze_engine, resume_engine]):
                service.analyze_theme_package(str(package), model_id="test/model")
                resumed = service.resume_classification(
                    str(output), reference_attempts=1, batch_attempts=1
                )
            self.assertTrue(resumed["ok"])
            self.assertTrue(resumed["policy_cache_injected_into_checkpoint"])
            self.assertEqual(resume_provider.calls, 1)
            self.assertEqual(resumed["api_calls"]["actual_total"], 1)
            self.assertTrue((output / "classification_output.zip").is_file())

    def test_structured_error_has_checkpoint_details(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "missing"
            payload = service.tool_error("resume_classification", ValueError("bad checkpoint"), output_dir=out)
            self.assertFalse(payload["ok"])
            self.assertEqual(payload["error"]["type"], "ValueError")
            self.assertIn("run_state", payload["error"]["details"])


if __name__ == "__main__":
    unittest.main()
