from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

from reference_classifier import BatchClassificationRunner, ReferenceClassifier
from reference_classifier.providers.base import VisionProvider
from reference_classifier.response import extract_message_text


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


def malformed_choices_dict() -> dict:
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 1,
        "model": "test/model",
        "system_fingerprint": None,
        "choices": {"unexpected": {"segments": [{"foo": "no model answer here"}]}},
        "usage": {"total_tokens": 123},
    }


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
        "theme_count": 2,
        "themes": [
            {
                "theme_id": "theme_001",
                "name": "A",
                "direction_prompt": "prompt A",
                "reference": {"path": "references/reference_01.jpg", "original_name": ref_a.name, "type": "image/jpeg", "size": ref_a.stat().st_size},
            },
            {
                "theme_id": "theme_002",
                "name": "B",
                "direction_prompt": "prompt B",
                "reference": {"path": "references/reference_02.jpg", "original_name": ref_b.name, "type": "image/jpeg", "size": ref_b.stat().st_size},
            },
        ],
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("theme_config.json", json.dumps(manifest, ensure_ascii=False))
        zf.write(ref_a, "references/reference_01.jpg")
        zf.write(ref_b, "references/reference_02.jpg")


class V022Tests(unittest.TestCase):
    def test_choices_dict_numeric_mapping_is_supported(self):
        payload = {
            "choices": {
                "0": {"message": {"content": [{"type": "text", "text": "hello-dict-choice"}]}}
            }
        }
        self.assertEqual(extract_message_text(payload), "hello-dict-choice")

    def test_choices_dict_single_choice_is_supported(self):
        payload = {"choices": {"message": {"content": "hello-single-choice"}}}
        self.assertEqual(extract_message_text(payload), "hello-single-choice")

    def test_adaptive_split_4_to_2_to_1_and_diagnostic_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            refs = root / "refs"
            photos = root / "photos"
            output = root / "output"
            refs.mkdir()
            photos.mkdir()
            ref_a = refs / "a.jpg"
            ref_b = refs / "b.jpg"
            make_jpg(ref_a, "white")
            make_jpg(ref_b, "gray")
            package = root / "themes.album-theme.zip"
            make_theme_package(package, ref_a, ref_b)
            for index, color in enumerate(["red", "blue", "green", "yellow"], start=1):
                make_jpg(photos / f"img_{index}.jpg", color)

            # 2 reference calls, then 4-image score fails structurally,
            # first 2-image sub-batch also fails, then 1+1 and the second 2 succeed.
            provider = SequenceProvider([
                completion(raw_policy("A")),
                completion(raw_policy("B")),
                malformed_choices_dict(),
                malformed_choices_dict(),
                completion({"1": {"theme_scores": {"theme_001": 91, "theme_002": 9}}}),
                completion({"1": {"theme_scores": {"theme_001": 12, "theme_002": 88}}}),
                completion({
                    "1": {"theme_scores": {"theme_001": 75, "theme_002": 25}},
                    "2": {"theme_scores": {"theme_001": 30, "theme_002": 82}},
                }),
            ])
            events = []
            runner = BatchClassificationRunner(
                ReferenceClassifier(provider, model_id="test/model"),
                theme_package=package,
                input_path=photos,
                output_dir=output,
                batch_size=4,
                batch_attempts=1,
                reference_attempts=1,
                adaptive_split=True,
                progress_callback=events.append,
            )
            result = runner.run()
            self.assertTrue(result["ok"])
            self.assertEqual(len(result["results"]), 4)
            self.assertTrue((output / "classification_output.zip").is_file())
            failures = sorted((output / ".reference-classifier" / "failures").glob("*.json"))
            self.assertGreaterEqual(len(failures), 2)
            diagnostic = json.loads(failures[0].read_text(encoding="utf-8"))
            self.assertEqual(diagnostic["schema_version"], "reference-classifier-failure-v1")
            self.assertIn("choices", diagnostic["response"])
            split_events = [event for event in events if event.get("event") == "batch_split"]
            self.assertGreaterEqual(len(split_events), 2)
            self.assertEqual(len(provider.calls), 7)


if __name__ == "__main__":
    unittest.main()
