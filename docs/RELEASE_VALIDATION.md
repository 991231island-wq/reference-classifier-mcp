# Release Validation

Validated combination:

- Reference Classifier Core **v0.2.3**
- Reference Classifier MCP **v0.1.2**
- Windows / Python 3.11 local MCP environment
- Codex MCP host
- ModelScope provider with `Qwen/Qwen3.5-397B-A17B`

Validation date: **2026-08-27**.

## Offline MCP self-test

Passed:

```text
[PASS] Reference Classifier MCP self-test
  ✓ MCPServer import
  ✓ 5 tools registered
    - analyze_theme_package
    - classify_directory
    - classify_images
    - inspect_theme_package
    - resume_classification
No network/API was used.
```

## Codex → MCP tool roundtrip

`inspect_theme_package` successfully inspected a real `.album-theme.zip` and returned six themes:

```text
强曝光、柔焦、🌆平光、暗调、逆光、闪光灯
```

## Frozen Policy analysis

`analyze_theme_package` completed successfully:

```text
theme_count: 6
policy_set_id: pset-f950cf37405b53f86349
cache_success: true
reference_analysis_calls: 6
classification_calls: 0
actual_total: 6
```

## Cached `classify_images`

Two real images were classified using the in-process Frozen Policy:

```text
policy_cache_hit: true
reference_analysis_calls: 0
classification_calls: 1
actual_total: 1
minimum_calls_avoided: 6
retry: 0
adaptive_split: 0
```

This verifies that cached classification did not repeat the six reference-analysis calls.

## Cached `classify_directory`

A four-image directory completed successfully:

```text
image_count: 4
policy_cache_hit: true
reference_analysis_calls: 0
classification_calls: 1
actual_total: 1
minimum_calls_avoided: 6
retry: 0
adaptive_split: 0
```

## Checkpoint resume

An interrupted 34-image job was resumed:

```text
completed_before_resume: 8
newly_completed: 26
final_total: 34
policy_cache_hit: true
reference_analysis_calls: 0
classification_calls: 7
actual_total: 7
minimum_calls_avoided: 8
```

This verifies that resume continued from prior progress without re-analyzing references.

## Status

The combination **Core v0.2.3 + MCP v0.1.2** passed the local end-to-end release-candidate flow:

```text
Codex
  → MCP
  → Reference Classifier Core
  → ModelScope / Qwen
  → Frozen Policy reuse
  → image classification
  → directory export
  → checkpoint resume
```

The validation above is an observed local integration test, not a claim of compatibility with every MCP host, operating system, model, or provider.
