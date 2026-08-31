# Reference Classifier

**Reference-guided visual classification for AI agents — bring your own vision model.**

Reference Classifier lets you define classification rules with **reference images**, then classify, score,
rank, and organize large image sets through an MCP-compatible AI agent workflow.

Instead of hard-coding fixed labels, you can define a theme with:

- a theme name
- a reference image
- an optional direction prompt

The system analyzes those references into a reusable **Frozen Policy**, then scores every dataset image
against all themes and assigns each image to its best-matching theme.

> **Reference images define the rule. Change the references, change the classifier.**

---

## Why Reference Classifier?

Traditional image classification usually starts from fixed labels or a model trained for a predefined
taxonomy.

Reference Classifier is designed for cases where the user already knows **what the target should look like**
but does not want to train a dedicated classifier.

Example themes:

```text
Strong Exposure
Soft Focus
Flat Lighting
Dark Tone
Backlight
Flash
```

Or:

```text
Commercial Photography
Mobile Snapshot
Cinematic
Vintage
Minimal
Fresh
```

The categories are defined by your own reference images.

---

## Architecture

```text
Natural Language
      ↓
Reference Classifier Skill
      ↓
Reference Classifier MCP
      ↓
Reference Classifier Core
      ↓
Provider Adapter
      ↓
Your Vision Model API
```

The project is split into three layers:

| Layer | Version | Responsibility |
|---|---:|---|
| `skill/` | v0.2.0 | Agent orchestration: decides which MCP tool to use, when to reuse a policy, and when to resume |
| `mcp/` | v0.2.0 | MCP server exposing Reference Classifier capabilities to Codex / Claude / Cursor / other MCP hosts |
| `core/` | v0.3.0 | Provider-neutral classification engine, batching, ranking, checkpoint/resume, API-call accounting |

---

## BYOM — Bring Your Own Vision Model

Reference Classifier is **not tied to ModelScope or Qwen**.

The recommended generic integration path is an **OpenAI-compatible multimodal Chat Completions API**.

Configure:

```text
REFERENCE_CLASSIFIER_PROVIDER=openai-compatible
REFERENCE_CLASSIFIER_MODEL=your-vision-model-id
REFERENCE_CLASSIFIER_BASE_URL=https://your-provider.example/v1/chat/completions
REFERENCE_CLASSIFIER_API_KEY=YOUR_SECRET
```

The model must support:

- image + text input
- multimodal chat/completions style requests
- sufficiently reliable structured output for classification

ModelScope remains available as an optional compatibility preset for existing users.

---

## Provider Configuration

### Generic OpenAI-compatible provider

```json
{
  "mcpServers": {
    "reference_classifier": {
      "command": "reference-classifier-mcp",
      "args": [],
      "env": {
        "REFERENCE_CLASSIFIER_PROVIDER": "openai-compatible",
        "REFERENCE_CLASSIFIER_MODEL": "your-vision-model-id",
        "REFERENCE_CLASSIFIER_BASE_URL": "https://your-provider.example/v1/chat/completions",
        "REFERENCE_CLASSIFIER_API_KEY": "YOUR_SECRET"
      }
    }
  }
}
```

### ModelScope compatibility preset

```json
{
  "mcpServers": {
    "reference_classifier": {
      "command": "reference-classifier-mcp",
      "args": [],
      "env": {
        "REFERENCE_CLASSIFIER_PROVIDER": "modelscope",
        "REFERENCE_CLASSIFIER_MODEL": "Qwen/Qwen3.5-397B-A17B",
        "MODELSCOPE_TOKEN": "YOUR_TOKEN"
      }
    }
  }
}
```

Never commit real API keys or tokens to GitHub.

---

## MCP Tools

Reference Classifier MCP exposes five tools:

### `inspect_theme_package`

Inspect an `.album-theme.zip` package and return its themes and metadata.

**No model API call is required.**

### `analyze_theme_package`

Analyze the reference images in a theme package and freeze them into a reusable Policy Set.

### `classify_images`

Classify one or more explicit image files and return theme scores and final assignment.

### `classify_directory`

Classify an entire directory, rank images inside each theme, preserve originals, and export structured results.

### `resume_classification`

Resume an interrupted directory job from an existing checkpoint.

---

## Frozen Policy Cache

A key optimization is to analyze a reference theme package once, then reuse the resulting policy.

```text
analyze_theme_package
        ↓
Frozen Policy Cache
        ↓
classify_images
classify_directory
resume_classification
```

A valid cache hit avoids unnecessary repeated reference-analysis API calls.

---

## API Call Accounting

The project measures **API call count**, not provider-specific billing units.

When available, results report:

- reference analysis calls
- classification calls
- format repair calls
- provider retry calls
- adaptive split activity
- actual total calls
- minimum calls avoided by cache/checkpoint reuse

This keeps the accounting portable across different providers.

---

## `.album-theme.zip`

A theme package is a portable classification definition.

It can contain:

- theme names
- original reference images
- optional direction prompts
- theme order and metadata

The visual app that creates these packages can be separate from the classifier itself.

---

## Install from Source

Requirements:

```text
Python 3.10+
```

Clone:

```powershell
git clone https://github.com/991231island-wq/reference-classifier-mcp.git
cd reference-classifier-mcp
```

Create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install Core and MCP:

```powershell
python -m pip install -e .\core
python -m pip install -e .\mcp
```

Run the MCP offline self-test:

```powershell
reference-classifier-mcp-selftest
```

No external model API is used by the self-test.

---

## Install the Skill in Codex

Copy the `skill/` directory to:

```text
~/.codex/skills/reference-classifier
```

On Windows:

```powershell
New-Item -ItemType Directory -Force "$HOME\.codex\skills" | Out-Null

Copy-Item `
  ".\skill" `
  "$HOME\.codex\skills\reference-classifier" `
  -Recurse -Force
```

Restart Codex and run:

```text
/skills
```

You should see:

```text
reference-classifier
```

Then users can simply say:

```text
Check which themes are inside album-theme.zip.
```

or:

```text
Learn this reference theme package and classify the images in test_images.
```

The Skill decides which MCP tool to call.

---

## Expected Workflow

```text
1. Prepare or load an .album-theme.zip
2. Inspect the package if needed
3. Analyze reference images once
4. Reuse the Frozen Policy
5. Classify files or directories
6. Resume from checkpoint if interrupted
7. Export organized results
```

---

## Output Safety

Directory classification is designed to:

- preserve original images
- copy results instead of moving originals
- avoid deleting source files
- keep checkpoint state for interrupted jobs
- rebuild final ranked output from accumulated results

---

## Current Versions

```text
Reference Classifier Core  v0.3.0
Reference Classifier MCP   v0.2.0
Reference Classifier Skill v0.2.0
```

---

## Validation

Offline validation for this release:

```text
Core: 20 / 20 tests passed
MCP:  11 / 11 tests passed
```

Also validated with a local OpenAI-compatible HTTP end-to-end flow:

```text
REFERENCE_CLASSIFIER_* configuration
→ provider=auto
→ OpenAICompatibleProvider
→ HTTP POST
→ reference policy analysis
→ Frozen Policy reuse
→ image classification
```

The previous end-to-end workflow was also validated with a real MCP host:

```text
Codex
→ Skill
→ MCP
→ Core
→ vision-model provider
→ classification
→ checkpoint / resume
```

Different third-party multimodal providers can vary in their exact OpenAI-compatible behavior, so a small
provider-specific smoke test is recommended before large batch jobs.

---

## Repository Structure

```text
reference-classifier-mcp/
├── README.md
├── .gitignore
├── .github/
│   └── workflows/
│       └── tests.yml
├── core/
├── mcp/
├── skill/
└── docs/
```

---

## Security

Do not commit:

```text
.env
API keys
tokens
.venv/
private images
private theme packages
classification outputs
checkpoints containing sensitive paths
```

Use environment variables or your MCP host's secret-management mechanism.

---

## License

No open-source license has been selected yet.

Before public reuse/distribution terms are finalized, please refer to the repository owner for permission.

---

## Project

GitHub:

https://github.com/991231island-wq/reference-classifier-mcp
