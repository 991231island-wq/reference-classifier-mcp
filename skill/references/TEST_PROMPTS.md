# Manual Skill Test Prompts

## Should trigger Reference Classifier

1. 检查 album-theme.zip 里有哪些分类主题。
2. 先分析这个主题包，后面我要继续用它分类。
3. 用刚才缓存的分类标准整理 test_images 文件夹。
4. 刚才的批量分类中断了，从 output 目录继续跑。
5. 告诉我这次实际调用了多少次 API，有没有重复分析参考图。

## Should not trigger

1. 解释一下什么是图像分类。
2. 帮我写一个普通 Python 排序函数。
3. 把这张照片调亮一点。
4. 生成一张风景图。
5. 总结一篇 PDF。

## Regression expectations

For the same unchanged theme package in one MCP process:
- first policy analysis may call the model once per reference theme
- later cached image/directory classification should use zero reference-analysis calls
- resume should continue from checkpoint rather than restart completed batches

## Provider regression

- With generic `REFERENCE_CLASSIFIER_*` variables configured, model-backed tools should run without a ModelScope token.
- With only a legacy `MODELSCOPE_TOKEN`, auto mode may still use the ModelScope compatibility path.
- With no provider configuration, the agent should surface an actionable configuration error rather than assuming ModelScope.
