# Architecture

```text
.album-theme.zip
      |
      v
Reference Classifier MCP
  | inspect/analyze/classify/resume tools
  v
reference-classifier-core 0.2.3
  | policy / freeze / scoring / batch / checkpoint / export
  v
Vision Provider
  |- ModelScope
  `- OpenAI-compatible
```

MCP is an adapter. Classification semantics live in Core.

Policy cache is process-local and keyed by theme package signature + provider class + model id. Directory runs rely on Core checkpoints because they must survive process restarts.


## API Call Accounting

MCP does not expose provider-specific billing units. Core v0.2.3 tracks real provider request attempts and per-purpose logical calls. MCP augments this with planned minimum calls, Policy-cache reuse, checkpoint reuse and adaptive-split metadata.
