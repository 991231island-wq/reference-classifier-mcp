# Reference Classifier MCP

Reference-guided visual classification for AI agents.

This repository contains the two components that were validated together:

- **Reference Classifier Core v0.2.3** — reference-policy analysis, visual scoring, batching, ranking, export, checkpoint/resume and API-call accounting.
- **Reference Classifier MCP v0.1.2** — MCP server exposing the Core to Codex and other MCP hosts.

The project uses a portable `.album-theme.zip` package containing category names, reference images and optional classification guidance. A theme package is analyzed into a frozen Policy Set, which can then be reused for image classification without repeatedly analyzing the references in the same MCP server process.

## Repository layout

```text
reference-classifier-mcp/
├── core/                   # reference-classifier-core v0.2.3
├── mcp/                    # reference-classifier-mcp v0.1.2
├── docs/
│   └── RELEASE_VALIDATION.md
├── .github/
│   └── workflows/
│       └── tests.yml
├── .gitignore
└── README.md
```

## MCP tools

The MCP server exposes five tools:

- `inspect_theme_package` — inspect a theme package without model API calls.
- `analyze_theme_package` — analyze references, freeze a Policy Set, and cache it in the MCP process.
- `classify_images` — classify a small list of images using the cached Policy when compatible.
- `classify_directory` — batch-classify a directory and export ranked results.
- `resume_classification` — continue an interrupted directory job from its checkpoint.

## API-call accounting

The Core/MCP track **API call counts**, rather than provider-specific billing units. Tool results can report reference-analysis calls, classification calls, format-repair calls, provider retries, adaptive splitting and minimum calls avoided through cache/checkpoint reuse.

This keeps the architecture provider-agnostic: ModelScope, OpenAI-compatible providers, or future providers can use different billing systems without changing the Core accounting model.

## Install from this repository on Windows

Python 3.10+ is required.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .\core
python -m pip install -e .\mcp
```

Run the offline self-tests:

```powershell
reference-classifier-selftest
reference-classifier-mcp-selftest
```

The MCP self-test does not call a model API.

## ModelScope configuration

Set the token in the environment of the MCP server process. Do **not** commit it to GitHub.

```powershell
$env:MODELSCOPE_TOKEN="YOUR_TOKEN"
```

Default model:

```text
Qwen/Qwen3.5-397B-A17B
```

## Codex MCP configuration

After installing the repository into a virtual environment, configure Codex to launch the MCP executable from that environment. Example:

```toml
[mcp_servers.reference_classifier]
command = "E:\\path\\to\\reference-classifier-mcp\\.venv\\Scripts\\reference-classifier-mcp.exe"
env_vars = ["MODELSCOPE_TOKEN"]
enabled = true
startup_timeout_sec = 30
tool_timeout_sec = 600
```

Then restart Codex so the MCP server is started with the current installation.

## Typical flow

```text
AI Agent / MCP Host
        ↓
inspect_theme_package
        ↓
analyze_theme_package
        ↓
Frozen Policy Cache
        ↓
classify_images / classify_directory
        ↓
checkpoint + ranked exports
        ↓
resume_classification (when needed)
```

Within the same MCP server process, a compatible frozen Policy can be reused so classification does not re-run reference analysis.

## Output safety

The Core defaults to copying source images into result folders. It does not move, delete, or overwrite the original images as part of the normal batch export flow.

## Documentation

- Core documentation: [`core/README.md`](core/README.md)
- MCP documentation: [`mcp/README.md`](mcp/README.md)
- End-to-end validation: [`docs/RELEASE_VALIDATION.md`](docs/RELEASE_VALIDATION.md)
- Core changelog: [`core/CHANGELOG.md`](core/CHANGELOG.md)
- MCP changelog: [`mcp/CHANGELOG.md`](mcp/CHANGELOG.md)

## Security

Never commit API tokens, `.env` files containing secrets, private image datasets, exported checkpoints, or classification output directories. The repository-level `.gitignore` excludes common local artifacts, but always review `git status` before pushing.

## License

A public license has **not** been selected in this repository package. Choose a license (for example MIT, Apache-2.0, or a proprietary license) before you want to grant public reuse rights.
