# Reference Classifier Core v0.2.3

参考图驱动的通用视觉分类核心。它把“主题名称 + 参考图 + 可选描述”先转换为稳定的 Reference Policy，再用同一套 Frozen Policy Set 对候选图片进行多主题绝对评分、唯一归类、稳定排序和文件导出。

v0.2.0 开始，Core 可以直接读取 **AI 相册自动分类助手（ModelScope 创空间）导出的 `.album-theme.zip`**，因此 Web、Python Core、未来 MCP / Skill 可以共用同一种主题格式。

## 1. 安装

```powershell
pip install reference_classifier_core-0.2.3-py3-none-any.whl
```

安装后先做离线自检：

```powershell
reference-classifier-selftest
```

## 2. 统一主题包

创空间导出的文件：

```text
AI相册主题_2026-08-27.album-theme.zip
├── theme_config.json
└── references/
    ├── reference_01.jpg
    ├── reference_02.jpg
    └── ...
```

Core 读取的是用户原始设置：

- 主题名称
- 原始参考图
- “让 AI 注意什么”的描述
- 主题顺序 / theme_id

**不会复用旧 AI Policy。** 每次正式任务按当前模型重新分析参考图并 Freeze，因此主题包不绑定某个模型。

## 3. 正式批量分类

先设置 ModelScope Token：

```powershell
$env:MODELSCOPE_TOKEN="你的 Token"
```

先 Dry Run（不联网、不消耗 API）：

```powershell
reference-classifier-run `
  --theme-package ".\光影分类.album-theme.zip" `
  --input "E:\待分类照片" `
  --output ".\output" `
  --dry-run
```

确认计划后正式运行：

```powershell
reference-classifier-run `
  --theme-package ".\光影分类.album-theme.zip" `
  --input "E:\待分类照片" `
  --output ".\output"
```

输出：

```text
output/
├── 强曝光/
│   ├── 0001.jpg
│   └── ...
├── 柔焦/
├── 平光/
├── 暗调/
├── 逆光/
├── 闪光灯/
├── ranking_report.csv
├── classification_result.json
├── classification_policy.json
├── classification_output.zip
└── .reference-classifier/
    └── checkpoint.json
```

原图默认 **只复制，不移动、不删除、不覆盖**。

## 4. Batch Strategy：不再固定每 4 张

默认：

```powershell
--batch-size auto
```

Core 会结合：

- 当前模型的库内保守 ModelBatchProfile
- 主题数量
- `--detail auto|fine|normal|coarse`

选择本次任务的固定 batch size。`auto` 默认不会仅因为主题少就激进放大批量；只有 `coarse` 明确偏向省 API 时才会在适合条件下上调。当前支持：

```text
1 / 2 / 3 / 4 / 5 / 6 / 7 / 8
```

例如：

```powershell
--batch-size 2
```

可强制每批 2 张；

```powershell
--batch-size 6
```

可强制每批 6 张。

> ModelBatchProfile 是 Reference Classifier 自己的经验性保守策略，**不是模型厂商官方容量/限制**。未知模型默认使用更保守的设置；用户始终可以手动覆盖。

### `--detail`

- `fine`：细粒度视觉差异优先，自动策略通常减少单批图片数。
- `normal`：常规分类，偏保守。
- `coarse`：类别差异明显时优先减少 API 次数。
- `auto`：默认折中。

对于“强曝光 / 柔焦 / 平光 / 暗调 / 逆光 / 闪光灯”这种细微光影主题，建议从 `auto` 或 `fine` 开始，不建议为了省 API 直接塞 8 张。

## 5. 动态 Contact Sheet

v0.2.0+ 支持 1~8 张：

```text
1 张  -> 1×1
2~4张 -> 2 列
5~6张 -> 3×2
7~8张 -> 4×2
```

每张候选图在临时 Contact Sheet 中使用 `contain`，**不裁切原图内容**。批量增大时 Core 会适当调整 tile 尺寸，避免整张 Contact Sheet 无限制膨胀。

## 6. 断点恢复

## 6.1 v0.2.1：失败时自动导出部分结果

如果图片批次中途失败，只要前面已经有成功结果，Core 会在保存 checkpoint 后自动生成：

```text
output/
├── partial/
│   ├── 各主题分类目录/
│   ├── ranking_report.csv
│   ├── classification_result.json
│   ├── classification_policy.json
│   └── recovery_checkpoint.json
└── partial_classification_output.zip
```

这样前面已经完成、已经消耗 API 得到的图片可以立即取走。之后使用 `--resume` 继续；全部完成后，最终导出会自动清理旧的 `partial/` 和 `partial_classification_output.zip`，避免和完整结果混淆。

v0.2.1 同时增强了 ModelScope / OpenAI-compatible `choices` 返回解析，兼容 `message.content` 为字符串、数组、嵌套 text/value、reasoning/analysis、tool-call arguments 等常见形态，并在失败提示中增加字段类型信息，便于定位 Provider 结构变化。

## 6.2 v0.2.2：异常响应诊断 + 自适应降批量

评分批次如果连续无法解析，默认不会马上中止任务，而是自动降低 Contact Sheet 批量：

```text
4 张失败 → 2 + 2
2 张失败 → 1 + 1
1 张仍失败 → 保存断点 + 部分结果后暂停
```

自适应拆分只针对“模型已经返回内容但结构/评分 JSON 无法使用”的情况；网络断线、鉴权失败等 Provider 传输错误不会盲目拆批，以免额外消耗 API。主批次仍使用 `--batch-attempts` 的重试次数；进入自适应子批次后，每个更小批次默认只尝试 1 次再继续拆分，用来控制异常情况下的额外 API 调用次数。需要关闭时可使用：

```powershell
reference-classifier-run ... --no-adaptive-split
```

当 ModelScope / OpenAI-compatible 返回无法识别时，原始响应会自动保存到：

```text
output/.reference-classifier/failures/
```

文件名会包含 Batch、起始图片、批量大小和尝试次数，例如：

```text
batch_007_start_0025_n04_attempt_1_response.json
```

其中包含模型 ID、图片列表、错误类型、response shape、原始 API JSON，以及存在时的格式修复响应。这样 Provider 再出现新结构时可以直接定位，不需要靠日志猜测。v0.2.2 继续兼容 v0.2.0 / v0.2.1 的 `checkpoint.json`，可直接升级 Wheel 后使用原输出目录 `--resume`。


每个成功参考主题、每个成功图片批次都会立即写入：

```text
output/.reference-classifier/checkpoint.json
```

中途失败后：

```powershell
reference-classifier-run `
  --theme-package ".\光影分类.album-theme.zip" `
  --input "E:\待分类照片" `
  --output ".\output" `
  --resume
```

恢复前会校验：

- 主题包签名
- 输入图片签名
- 模型 ID
- batch size

已成功的参考主题不会重新分析，已成功的图片批次不会重新评分，因此不会因为一次中断把前面的 API 全部再调用一遍。

## 7. 输出排序规则

每张图片只进入一个主题。主题内部固定：

```text
similarity_score DESC
confidence DESC
original_index ASC
```

然后重命名为：

```text
0001.jpg
0002.jpg
0003.png
...
```

CSV / JSON 中保留原始相对路径和评分信息，可以追溯。

## 8. 其他 Provider

Core 不管理 OAuth。ModelScope 只是一个 Provider Adapter。

也支持 OpenAI-compatible chat/completions 接口：

```powershell
$env:OPENAI_API_KEY="..."
reference-classifier-run `
  --provider openai-compatible `
  --base-url "https://example.com/v1/chat/completions" `
  --model "your-vision-model" `
  --theme-package ".\themes.album-theme.zip" `
  --input ".\photos" `
  --output ".\output"
```

## 9. Smoke Test

真实 ModelScope 小规模验证仍保留：

```powershell
reference-classifier-smoke --help
```

这个命令适合验证 Provider + Model + Policy + scoring 链路；正式批处理使用 `reference-classifier-run`。
