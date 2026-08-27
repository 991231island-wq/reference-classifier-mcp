# Changelog

## 0.2.3
- Added request-level API call accounting for OpenAI-compatible / ModelScope providers.
- Added per-purpose accounting in `ReferenceClassifier`: reference analysis, classification, format repair, provider retries.
- Added `initial_policy_set` to `BatchClassificationRunner` so callers can safely reuse an already-frozen Policy Set without repeating reference analysis.
- Kept v0.2.x checkpoint schema compatibility.

## 0.2.2
- Adaptive split for malformed scoring responses, failure diagnostics and partial exports.
