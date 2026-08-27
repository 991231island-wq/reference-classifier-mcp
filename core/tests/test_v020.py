from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

from reference_classifier import (
    BatchClassificationRunner,
    BatchRunError,
    ReferenceClassifier,
    load_theme_package,
    make_contact_sheet,
    resolve_batch_plan,
)
from reference_classifier.providers.base import VisionProvider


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


def completion(obj: dict) -> dict:
    return {"choices": [{"message": {"content": json.dumps(obj, ensure_ascii=False)}}]}


class SequenceProvider(VisionProvider):
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, *, model_id, messages, temperature=0, max_tokens=1200, stream=False, extra_payload=None):
        self.calls.append({"model_id": model_id, "max_tokens": max_tokens})
        if not self.responses:
            raise AssertionError("No fake response left")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make_jpg(path: Path, color: str) -> None:
    Image.new("RGB", (640, 480), color).save(path, format="JPEG")


def make_theme_package(path: Path, ref_a: Path, ref_b: Path) -> None:
    manifest = {
        "schema_version": "album-theme-v1",
        "app": "AI 相册自动分类助手",
        "saved_at": "2026-08-27T00:00:00Z",
        "theme_count": 2,
        "themes": [
            {
                "theme_id": "theme_001",
                "name": "A",
                "direction_prompt": "prompt A",
                "reference": {
                    "path": "references/reference_01.jpg",
                    "original_name": ref_a.name,
                    "type": "image/jpeg",
                    "size": ref_a.stat().st_size,
                    "last_modified": 1,
                },
            },
            {
                "theme_id": "theme_002",
                "name": "B",
                "direction_prompt": "prompt B",
                "reference": {
                    "path": "references/reference_02.jpg",
                    "original_name": ref_b.name,
                    "type": "image/jpeg",
                    "size": ref_b.stat().st_size,
                    "last_modified": 2,
                },
            },
        ],
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("theme_config.json", json.dumps(manifest, ensure_ascii=False))
        zf.write(ref_a, "references/reference_01.jpg")
        zf.write(ref_b, "references/reference_02.jpg")


class V020Tests(unittest.TestCase):
    def test_theme_package_and_batch_plan(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            a = root / "a.jpg"
            b = root / "b.jpg"
            make_jpg(a, "white")
            make_jpg(b, "black")
            package_path = root / "themes.album-theme.zip"
            make_theme_package(package_path, a, b)
            package = load_theme_package(package_path)
            self.assertEqual(package.theme_count, 2)
            self.assertEqual(package.themes[0].name, "A")
            self.assertEqual(package.themes[1].reference_name, "b.jpg")

            plan_two = resolve_batch_plan(model_id="Qwen/Qwen3.5-397B-A17B", theme_count=2)
            plan_six = resolve_batch_plan(model_id="Qwen/Qwen3.5-397B-A17B", theme_count=6)
            plan_fine = resolve_batch_plan(model_id="Qwen/Qwen3.5-397B-A17B", theme_count=3, detail="fine")
            self.assertEqual(plan_two["batch_size"], 4)
            self.assertEqual(plan_six["batch_size"], 4)
            self.assertEqual(plan_fine["batch_size"], 2)

    def test_contact_sheet_supports_eight(self):
        with tempfile.TemporaryDirectory() as td:
            paths = []
            for index in range(8):
                path = Path(td) / f"{index}.jpg"
                make_jpg(path, "white")
                paths.append(path)
            url = make_contact_sheet(paths, cell_width=120, cell_height=120)
            self.assertTrue(url.startswith("data:image/jpeg;base64,"))

    def test_batch_runner_exports_real_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            refs = root / "refs"
            photos = root / "photos"
            output = root / "output"
            refs.mkdir()
            photos.mkdir()
            ref_a = refs / "ref_a.jpg"
            ref_b = refs / "ref_b.jpg"
            make_jpg(ref_a, "white")
            make_jpg(ref_b, "gray")
            package_path = root / "themes.album-theme.zip"
            make_theme_package(package_path, ref_a, ref_b)
            for index, color in enumerate(["red", "blue", "green", "yellow", "purple"], start=1):
                make_jpg(photos / f"img_{index}.jpg", color)

            provider = SequenceProvider([
                completion(raw_policy("A")),
                completion(raw_policy("B")),
                completion({
                    "1": {"theme_scores": {"theme_001": 90, "theme_002": 10}},
                    "2": {"theme_scores": {"theme_001": 20, "theme_002": 85}},
                }),
                completion({
                    "1": {"theme_scores": {"theme_001": 80, "theme_002": 30}},
                    "2": {"theme_scores": {"theme_001": 40, "theme_002": 88}},
                }),
                completion({
                    "1": {"theme_scores": {"theme_001": 70, "theme_002": 50}},
                }),
            ])
            engine = ReferenceClassifier(provider, model_id="test/model")
            runner = BatchClassificationRunner(
                engine,
                theme_package=package_path,
                input_path=photos,
                output_dir=output,
                batch_size=2,
                batch_attempts=1,
                reference_attempts=1,
            )
            result = runner.run()
            self.assertTrue(result["ok"])
            self.assertEqual(len(result["results"]), 5)
            self.assertTrue((output / "A" / "0001.jpg").is_file())
            self.assertTrue((output / "B" / "0001.jpg").is_file())
            self.assertTrue((output / "ranking_report.csv").is_file())
            self.assertTrue((output / "classification_result.json").is_file())
            self.assertTrue((output / "classification_policy.json").is_file())
            self.assertTrue((output / "classification_output.zip").is_file())
            self.assertTrue((photos / "img_1.jpg").is_file())  # originals untouched
            self.assertEqual(len(provider.calls), 5)
            payload = json.loads((output / "classification_result.json").read_text(encoding="utf-8"))
            self.assertNotIn("source_path", payload["results"][0])
            self.assertIn("new_filename", payload["results"][0])


    def test_interruption_exports_partial_results_and_resume_cleans_them(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            refs = root / "refs"
            photos = root / "photos"
            output = root / "output"
            refs.mkdir()
            photos.mkdir()
            ref_a = refs / "ref_a.jpg"
            ref_b = refs / "ref_b.jpg"
            make_jpg(ref_a, "white")
            make_jpg(ref_b, "gray")
            package_path = root / "themes.album-theme.zip"
            make_theme_package(package_path, ref_a, ref_b)
            for index in range(5):
                make_jpg(photos / f"img_{index}.jpg", "red")

            first_provider = SequenceProvider([
                completion(raw_policy("A")),
                completion(raw_policy("B")),
                completion({
                    "1": {"theme_scores": {"theme_001": 90, "theme_002": 10}},
                    "2": {"theme_scores": {"theme_001": 20, "theme_002": 85}},
                }),
                RuntimeError("simulated batch outage"),
            ])
            first_runner = BatchClassificationRunner(
                ReferenceClassifier(first_provider, model_id="test/model"),
                theme_package=package_path,
                input_path=photos,
                output_dir=output,
                batch_size=2,
                batch_attempts=1,
                reference_attempts=1,
            )
            with self.assertRaises(BatchRunError) as ctx:
                first_runner.run()
            self.assertIn("部分结果包", str(ctx.exception))
            self.assertTrue((output / "partial_classification_output.zip").is_file())
            self.assertTrue((output / "partial" / "ranking_report.csv").is_file())
            self.assertTrue((output / "partial" / "classification_result.json").is_file())
            self.assertTrue((output / "partial" / "classification_policy.json").is_file())
            self.assertTrue((output / "partial" / "recovery_checkpoint.json").is_file())
            partial_payload = json.loads((output / "partial" / "classification_result.json").read_text(encoding="utf-8"))
            self.assertEqual(partial_payload["schema_version"], "reference-classification-partial-result-v1")
            self.assertEqual(len(partial_payload["results"]), 2)
            checkpoint = json.loads((output / ".reference-classifier" / "checkpoint.json").read_text(encoding="utf-8"))
            self.assertEqual(checkpoint["completed_images"], 2)
            self.assertEqual(checkpoint["status"], "interrupted")
            self.assertTrue(checkpoint.get("partial_export", {}).get("zip_path"))

            second_provider = SequenceProvider([
                completion({
                    "1": {"theme_scores": {"theme_001": 75, "theme_002": 25}},
                    "2": {"theme_scores": {"theme_001": 30, "theme_002": 86}},
                }),
                completion({
                    "1": {"theme_scores": {"theme_001": 65, "theme_002": 55}},
                }),
            ])
            second_runner = BatchClassificationRunner(
                ReferenceClassifier(second_provider, model_id="test/model"),
                theme_package=package_path,
                input_path=photos,
                output_dir=output,
                batch_size=2,
                batch_attempts=1,
                reference_attempts=1,
            )
            resumed = second_runner.run(resume=True)
            self.assertTrue(resumed["ok"])
            self.assertFalse((output / "partial_classification_output.zip").exists())
            self.assertFalse((output / "partial").exists())
            self.assertTrue((output / "classification_output.zip").is_file())
            self.assertEqual(len(second_provider.calls), 2)

    def test_resume_skips_successful_reference_and_batch_calls(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            refs = root / "refs"
            photos = root / "photos"
            output = root / "output"
            refs.mkdir()
            photos.mkdir()
            ref_a = refs / "ref_a.jpg"
            ref_b = refs / "ref_b.jpg"
            make_jpg(ref_a, "white")
            make_jpg(ref_b, "gray")
            package_path = root / "themes.album-theme.zip"
            make_theme_package(package_path, ref_a, ref_b)
            for index in range(5):
                make_jpg(photos / f"img_{index}.jpg", "red")

            first_provider = SequenceProvider([
                completion(raw_policy("A")),
                completion(raw_policy("B")),
                completion({
                    "1": {"theme_scores": {"theme_001": 90, "theme_002": 10}},
                    "2": {"theme_scores": {"theme_001": 20, "theme_002": 85}},
                }),
                RuntimeError("simulated batch outage"),
            ])
            first_runner = BatchClassificationRunner(
                ReferenceClassifier(first_provider, model_id="test/model"),
                theme_package=package_path,
                input_path=photos,
                output_dir=output,
                batch_size=2,
                batch_attempts=1,
                reference_attempts=1,
            )
            with self.assertRaises(BatchRunError):
                first_runner.run()
            self.assertEqual(len(first_provider.calls), 4)

            second_provider = SequenceProvider([
                completion({
                    "1": {"theme_scores": {"theme_001": 75, "theme_002": 25}},
                    "2": {"theme_scores": {"theme_001": 30, "theme_002": 86}},
                }),
                completion({
                    "1": {"theme_scores": {"theme_001": 65, "theme_002": 55}},
                }),
            ])
            second_runner = BatchClassificationRunner(
                ReferenceClassifier(second_provider, model_id="test/model"),
                theme_package=package_path,
                input_path=photos,
                output_dir=output,
                batch_size=2,
                batch_attempts=1,
                reference_attempts=1,
            )
            resumed = second_runner.run(resume=True)
            self.assertTrue(resumed["ok"])
            self.assertEqual(len(resumed["results"]), 5)
            self.assertEqual(len(second_provider.calls), 2)  # no reference or first-batch repeats


if __name__ == "__main__":
    unittest.main()
