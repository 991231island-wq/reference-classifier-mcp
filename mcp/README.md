# Reference Classifier MCP v0.1.2

把 `reference-classifier-core v0.2.3` 的参考图驱动视觉分类能力暴露成标准 MCP Tools。主题格式继续使用创空间导出的 `.album-theme.zip`。

## 这版的核心原则

底层统一统计 **API 调用次数**，不绑定 ModelScope 魔粒、美元、积分或其他 Provider 的计费单位。

MCP 返回会区分：

- `planned_minimum_this_call`：在不发生修复/重试/降批量时，本次最低预计 API 调用数。
- `actual_total`：本次真实 Provider 请求尝试总数。
- `actual_by_purpose`：参考图分析 / 图片分类 / JSON 格式修复等实际调用拆分。
- `provider_retry_calls`：Provider 内部网络/HTTP 重试产生的额外请求。
- `minimum_calls_avoided`：因为 Policy Cache 或 checkpoint 至少避免的重复调用数。

## Tools

- `inspect_theme_package`：读取主题包，0 API 调用。
- `analyze_theme_package`：分析全部参考图、Freeze，并把 Policy 缓存在当前 MCP 进程。
- `classify_images`：少量图片即时分类；复用 Policy Cache，并支持评分异常时自动降批量。
- `classify_directory`：完整目录分类；如果已有同主题包 + 同模型 Policy Cache，直接复用，不重新分析参考图。
- `resume_classification`：从 checkpoint 继续；如果断点卡在参考图阶段但 MCP 已有完整 Policy Cache，会安全注入缓存后继续。

所有 Tool 尽量返回结构化错误：`ok=false / error.type / error.message / error.details`，避免 Host 只看到笼统的 `Error executing tool`。

## 安装

Release 包内同时包含 Core 与 MCP Wheel：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install ".\reference_classifier_core-0.2.3-py3-none-any.whl" ".\reference_classifier_mcp-0.1.2-py3-none-any.whl"
```

自检：

```powershell
reference-classifier-mcp-selftest
```

## ModelScope

Token 放在 MCP Server 进程环境中，不作为 Tool 参数暴露：

```powershell
$env:MODELSCOPE_TOKEN="你的 Token"
```

默认模型：`Qwen/Qwen3.5-397B-A17B`。

## Codex / Claude Desktop / Cursor 等 stdio Host

让 Host 启动：

```text
<虚拟环境>\Scripts\reference-classifier-mcp.exe
```

并向该进程注入 `MODELSCOPE_TOKEN`。

直接手动执行 `reference-classifier-mcp` 后看起来“卡住”是正常的：stdio Server 正在等待 MCP Host 连接。

## Policy Cache 与 API 调用

推荐调用顺序：

```text
inspect_theme_package
→ analyze_theme_package
→ classify_images / classify_directory
```

同一个 MCP 进程内，后续分类会复用 `analyze_theme_package` 生成的 Frozen Policy，不再次分析参考图。

如果 MCP Server 进程重启，内存 Policy Cache 会消失；目录任务自己的 checkpoint 仍可用于 `resume_classification`。

## 安全边界

Tool 会读取本机图片与 ZIP；`classify_directory` 会向 `output_dir` 写入分类文件夹、CSV、JSON、Policy 和 ZIP。Core 默认复制图片，不移动、不覆盖原始图片。
