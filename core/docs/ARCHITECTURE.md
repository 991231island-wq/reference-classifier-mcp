# Architecture — v0.2.1

```text
                    .album-theme.zip
                          |
                          v
                  ThemePackage Loader
                          |
                          v
                   ReferenceClassifier
                    /             \
                   v               v
          Policy Pipeline      Scoring Pipeline
          - reference image    - frozen validation
          - prompt             - adaptive batch plan
          - normalize          - 1~8 Contact Sheet
          - validate           - absolute 0~100 scores
          - freeze             - deterministic assignment
                    \             /
                     v           v
                  BatchClassificationRunner
                     |           |
                     |           +--> checkpoint after every success
                     v
                 Ranked Export
          folders / CSV / JSON / Policy / ZIP
                          |
                          v
                    VisionProvider
                   /              \
                  v                v
        ModelScopeProvider   OpenAICompatibleProvider
```

## Boundary

Core v0.2.1 owns:

- theme package validation
- reference policy generation / validation / freeze
- adaptive Contact Sheet batching
- multi-theme absolute scoring
- deterministic assignment and ranking
- input signatures and checkpoint resume
- classified-file export

Core deliberately does **not** own:

- OAuth UI/session flows
- Gradio/Web UI
- user account storage
- provider billing rules
- model-vendor hard capacity claims

## Stable contracts

- theme package: `album-theme-v1`
- policy: `reference-policy-v1`
- policy set: `reference-policy-set-v1`
- score contract: `multi-theme-score-v1`
- checkpoint: `reference-classifier-checkpoint-v1`
- result: `reference-classification-result-v1`
- max themes: 8
- supported Contact Sheet batch: 1~8
- reference-image analysis always uses the complete image and preserves aspect ratio
- Frozen Policies are never regenerated during scoring/resume
- score ties are resolved by frozen theme order
- ranking: similarity DESC, confidence DESC, original_index ASC

## Batch Strategy

Batch count is no longer hardcoded to 4. `resolve_batch_plan()` selects a fixed size for one run from:

- model-specific conservative profile
- theme count
- detail preference (`auto/fine/normal/coarse`)
- optional manual override (`1..8`)

Profiles are library guidance, not official provider/model limits.
