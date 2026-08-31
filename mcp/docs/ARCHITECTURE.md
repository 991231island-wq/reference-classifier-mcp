# Architecture

```text
AI Agent / MCP Host
        ↓
Reference Classifier Skill (optional orchestration layer)
        ↓
Reference Classifier MCP
        ↓
Reference Classifier Core
        ↓
Provider Adapter
        ├─ OpenAI-compatible endpoint (generic BYOM path)
        └─ ModelScope preset (optional / backward compatible)
        ↓
Vision-capable model
```

The Skill decides *when* to inspect, analyze, classify or resume. MCP exposes executable tools. Core owns classification logic. The Provider adapter owns authentication and network calls.

Provider selection is intentionally outside the classification algorithm. Frozen Policy, ranking, checkpoint/resume and API-call accounting remain provider-neutral.
