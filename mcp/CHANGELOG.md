# Changelog

## 0.1.2
- Replaced provider-specific cost framing with API-call budgets/accounting.
- `classify_directory` now reuses a compatible in-process Frozen Policy cache instead of re-analyzing references.
- `resume_classification` can inject a compatible cached Policy into a checkpoint that was interrupted during reference analysis.
- `classify_images` now has scoring retries and adaptive 4→2→1 style splitting for malformed model responses.
- All tools return structured error objects instead of generic MCP execution errors where possible.
- Tool responses include actual API call totals, per-purpose breakdown, format-repair calls, provider retry attempts and minimum avoided calls.
- Requires Core >=0.2.3.

## 0.1.1
- Fixed Python 3.10/3.11 f-string compatibility in the OpenAI-compatible cache namespace.
