# Release checks — 0.2.1

本地发布构建已执行：

- Python `compileall`：通过
- `python -m unittest discover -s tests -v`：**11/11 通过**
- `reference-classifier-selftest`：通过（Fake Provider，无网络）
- 8 张 Contact Sheet：通过
- `.album-theme.zip` 解析：通过
- Batch Strategy auto / fine / manual：通过
- Fake Provider 完整链路：主题包 → 5 张图片 → 分类目录 / CSV / JSON / Policy / ZIP：通过
- Checkpoint 故障恢复：成功参考主题与成功 batch 不重复调用：通过
- Alternate `choices/message` 返回结构解析：通过
- Batch 中断后 partial 分类目录 / CSV / JSON / Policy / recovery checkpoint / ZIP 自动导出：通过
- Resume 完成后旧 partial 快照自动清理：通过
- Wheel 构建：通过
- Wheel 独立安装/import：通过
- Wheel 安装内容执行 `reference_classifier.cli_run --dry-run`：通过
- Wheel 安装内容执行批量导出 E2E（Fake Provider）：通过

v0.1.1 的真实 ModelScope 单主题 smoke test 已由实际使用环境验证通过。用户已在真实 ModelScope 环境完成 v0.2.0 的 6 主题 / 34 张图片批量运行，并实际暴露第 7 批 Provider 返回解析异常；v0.2.2 针对该问题增强 parser，并增加中断 partial 导出。建议用原断点执行 `--resume` 做最终在线回归。

## v0.2.2 additional checks

- [x] `choices` dict / numeric-key mapping parsing.
- [x] Raw malformed response saved under `.reference-classifier/failures/`.
- [x] Adaptive fallback 4 → 2 → 1 completes without losing prior rows.
- [x] Transport-style failures do not trigger adaptive splitting.
- [x] v0.2.0/v0.2.1 checkpoint schema remains unchanged.


## v0.2.3 additional checks

- API call accounting by purpose.
- OpenAI-compatible internal request retry accounting.
- `initial_policy_set` skips reference analysis while preserving theme/model validation.
- v0.2.x checkpoint schema remains unchanged.
