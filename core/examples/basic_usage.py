import os

from reference_classifier import ReferenceClassifier, ranking_report_csv
from reference_classifier.providers import ModelScopeProvider


provider = ModelScopeProvider(token=os.environ["MODELSCOPE_TOKEN"])
engine = ReferenceClassifier(provider, model_id="Qwen/Qwen3.5-397B-A17B")

# Replace with your own files.
themes = [
    engine.analyze_reference(
        theme_id="theme_001",
        theme_name="逆光",
        reference_image="references/backlight.jpg",
        direction_prompt="人物正面偏暗，外围具有明显轮廓光。",
    ),
    engine.analyze_reference(
        theme_id="theme_002",
        theme_name="闪光灯",
        reference_image="references/flash.jpg",
        direction_prompt="人物亮、背景暗，明显直闪拍摄感。",
    ),
]

policy_set = engine.freeze(themes)
results = engine.classify_images(["photos/001.jpg", "photos/002.jpg"], policy_set)
print(results)
print(ranking_report_csv(results, policy_set))
