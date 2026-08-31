from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from reference_classifier_mcp import service
from reference_classifier_mcp.cache import POLICY_CACHE


def completion(obj: dict) -> dict:
    return {"choices": [{"message": {"content": json.dumps(obj, ensure_ascii=False)}}]}


def raw_policy() -> dict:
    return {
        "analysis_direction": "visual style",
        "reference_summary": "neutral gray reference",
        "primary_goal": "match the visual reference",
        "core_features": [
            {"name": "lighting", "description": "lighting", "weight": 0.4, "positive_signals": ["soft"], "negative_signals": ["harsh"]},
            {"name": "composition", "description": "composition", "weight": 0.35, "positive_signals": ["centered"], "negative_signals": ["cropped"]},
            {"name": "texture", "description": "texture", "weight": 0.25, "positive_signals": ["clean"], "negative_signals": ["noisy"]},
        ],
        "positive_rules": ["similar lighting"],
        "negative_rules": ["opposite visual style"],
    }


class _Handler(BaseHTTPRequestHandler):
    responses: list[dict] = []
    received: list[dict] = []

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).received.append(payload)
        response = type(self).responses.pop(0)
        data = json.dumps(response, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):  # noqa: A003
        return


def make_image(path: Path, color: str) -> None:
    Image.new("RGB", (96, 96), color).save(path, format="JPEG")


def make_package(root: Path) -> Path:
    ref = root / "ref.jpg"
    make_image(ref, "gray")
    manifest = {
        "schema_version": "album-theme-v1",
        "app": "test",
        "saved_at": "2026-08-31T00:00:00Z",
        "theme_count": 1,
        "themes": [{
            "theme_id": "theme_001",
            "name": "Reference",
            "direction_prompt": "",
            "reference": {
                "path": "references/reference_01.jpg",
                "original_name": "ref.jpg",
                "type": "image/jpeg",
                "last_modified": 0,
            },
        }],
    }
    package = root / "theme.album-theme.zip"
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("theme_config.json", json.dumps(manifest))
        zf.write(ref, "references/reference_01.jpg")
    return package


class OpenAICompatibleE2EV020Tests(unittest.TestCase):
    def setUp(self):
        POLICY_CACHE.clear()

    def test_generic_environment_drives_real_local_http_provider(self):
        _Handler.responses = [
            completion(raw_policy()),
            completion({"1": {"theme_scores": {"theme_001": 93}}}),
        ]
        _Handler.received = []
        server = HTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                package = make_package(root)
                image = root / "candidate.jpg"
                make_image(image, "silver")
                env = {
                    "REFERENCE_CLASSIFIER_PROVIDER": "openai-compatible",
                    "REFERENCE_CLASSIFIER_MODEL": "local/vision-test",
                    "REFERENCE_CLASSIFIER_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                    "REFERENCE_CLASSIFIER_API_KEY": "local-secret",
                }
                with patch.dict(os.environ, env, clear=True):
                    analyzed = service.analyze_theme_package(str(package))
                    self.assertTrue(analyzed["ok"])
                    self.assertEqual(analyzed["provider"], "openai-compatible")
                    self.assertEqual(analyzed["model_id"], "local/vision-test")
                    self.assertEqual(analyzed["api_calls"]["actual_total"], 1)

                    result = service.classify_images(str(package), [str(image)], batch_size=1)
                    self.assertTrue(result["ok"])
                    self.assertTrue(result["policy_cache_hit"])
                    self.assertEqual(result["api_calls"]["reference_analysis_calls"], 0)
                    self.assertEqual(result["api_calls"]["classification_calls"], 1)
                    self.assertEqual(result["results"][0]["best_theme"], "theme_001")

                self.assertEqual(len(_Handler.received), 2)
                self.assertEqual(_Handler.received[0]["model"], "local/vision-test")
                self.assertEqual(_Handler.received[1]["model"], "local/vision-test")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
