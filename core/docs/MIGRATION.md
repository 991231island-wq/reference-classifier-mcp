# 从创空间模块迁移到 Core Package

## 最终目标

```text
                      .album-theme.zip
                             |
                  reference-classifier-core
                             ↑
          ┌──────────────────┼──────────────────┐
          │                  │                  │
   ModelScope 创空间       MCP Server        Python CLI
```

Web、CLI、MCP 使用同一套主题格式和同一套 Policy / scoring 核心。

## v0.2.0 的边界变化

相比 v0.1.x，Core 除算法外新增了可复用的批处理能力：

1. 读取创空间 `.album-theme.zip`。
2. 扫描图片目录。
3. 自动或手动选择 1~8 张/批。
4. 对成功参考主题和成功批次做 checkpoint。
5. 失败后 `--resume`，不重复成功 API。
6. 导出分类图片目录、CSV、JSON、Policy、ZIP。

OAuth、Gradio、浏览器草稿仍留在 Web Host，不进入 Core。

## 旧 RPC 到 Core API

### 参考图分析

```python
draft = engine.analyze_reference(
    theme_id="theme_001",
    theme_name="逆光",
    reference_image="backlight.jpg",
    direction_prompt="人物正面偏暗，外围有明显轮廓光",
)
```

### Freeze

```python
policy_set = engine.freeze(theme_drafts)
```

### 直接图片评分

```python
rows = engine.classify_images(files, policy_set, batch_size=4)
```

### v0.2.0 正式批处理

```python
from reference_classifier import BatchClassificationRunner, ReferenceClassifier
from reference_classifier.providers import ModelScopeProvider

engine = ReferenceClassifier(
    ModelScopeProvider(token="..."),
    model_id="Qwen/Qwen3.5-397B-A17B",
)

runner = BatchClassificationRunner(
    engine,
    theme_package="lighting.album-theme.zip",
    input_path=r"E:\photos",
    output_dir=r"E:\classified",
    batch_size="auto",
)

result = runner.run()
```

中断后：

```python
result = runner.run(resume=True)
```

## 下一步接回创空间

推荐把创空间 `reference_policy.py` / `multi_theme_scorer.py` 逐步变成薄适配层：

1. OAuth 仍由创空间拿用户 token。
2. 用 token 创建 `ModelScopeProvider`。
3. RPC payload 转 Core 参数。
4. Core dict 再包装成前端现有状态格式。
5. Web 自己保留 UI 草稿 / IndexedDB / 交互逻辑。

这样后续修分类算法、模型返回兼容、Batch Strategy，只维护 Core 一处。

## v0.2.1 中断结果行为

从 v0.2.1 起，图片批次中断且已有成功结果时，会自动生成 `output/partial/` 和 `partial_classification_output.zip`。断点协议仍兼容 v0.2.0；使用同一个 output 目录和 `--resume` 即可继续，不需要重新分析已经成功的参考主题或批次。
