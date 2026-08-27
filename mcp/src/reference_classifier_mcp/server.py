from __future__ import annotations

import os
from typing import Literal

from mcp.server import MCPServer

from . import service

mcp = MCPServer(
    "Reference Classifier",
    version="0.1.2",
    instructions=(
        "Use these tools for reference-guided visual classification. A portable .album-theme.zip contains "
        "theme names, reference images and optional guidance. Prefer inspect_theme_package before model/API calls. "
        "Reuse analyze_theme_package results through the in-process Policy cache. classify_directory and "
        "resume_classification return API-call accounting rather than provider-specific cost units."
    ),
)


def _safe(tool_name: str, fn, /, *args, **kwargs) -> dict:
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        context = {}
        if "output_dir" in kwargs:
            context["output_dir"] = kwargs["output_dir"]
        elif tool_name == "resume_classification" and args:
            context["output_dir"] = args[0]
        return service.tool_error(tool_name, exc, **context)


@mcp.tool()
def inspect_theme_package(theme_package: str) -> dict:
    """Inspect a 创空间 .album-theme.zip and list themes with zero model/API calls."""
    return _safe("inspect_theme_package", service.inspect_theme_package, theme_package)


@mcp.tool()
def analyze_theme_package(
    theme_package: str,
    provider: Literal["modelscope", "openai-compatible"] = "modelscope",
    model_id: str = "Qwen/Qwen3.5-397B-A17B",
    base_url: str = "",
    api_key_env: str = "",
    timeout: int = 120,
    max_attempts: int = 2,
    output_json: str = "",
) -> dict:
    """Analyze references, freeze one Policy Set, cache it, and report actual API-call counts."""
    return _safe(
        "analyze_theme_package",
        service.analyze_theme_package,
        theme_package,
        provider=provider,
        model_id=model_id,
        base_url=base_url,
        api_key_env=api_key_env,
        timeout=timeout,
        max_attempts=max_attempts,
        output_json=output_json,
    )


@mcp.tool()
def classify_images(
    theme_package: str,
    images: list[str],
    provider: Literal["modelscope", "openai-compatible"] = "modelscope",
    model_id: str = "Qwen/Qwen3.5-397B-A17B",
    base_url: str = "",
    api_key_env: str = "",
    timeout: int = 120,
    max_attempts: int = 2,
    batch_size: str = "auto",
    detail: Literal["auto", "fine", "normal", "coarse"] = "auto",
    batch_attempts: int = 2,
    adaptive_split: bool = True,
) -> dict:
    """Classify a small image list with Policy-cache reuse, retries/adaptive split, and API-call accounting."""
    requested: str | int = int(batch_size) if str(batch_size).isdigit() else batch_size
    return _safe(
        "classify_images",
        service.classify_images,
        theme_package,
        images,
        provider=provider,
        model_id=model_id,
        base_url=base_url,
        api_key_env=api_key_env,
        timeout=timeout,
        max_attempts=max_attempts,
        batch_size=requested,
        detail=detail,
        batch_attempts=batch_attempts,
        adaptive_split=adaptive_split,
    )


@mcp.tool()
def classify_directory(
    theme_package: str,
    input_path: str,
    output_dir: str,
    provider: Literal["modelscope", "openai-compatible"] = "modelscope",
    model_id: str = "Qwen/Qwen3.5-397B-A17B",
    base_url: str = "",
    api_key_env: str = "",
    timeout: int = 120,
    max_attempts: int = 2,
    batch_size: str = "auto",
    detail: Literal["auto", "fine", "normal", "coarse"] = "auto",
    recursive: bool = True,
    reference_attempts: int = 2,
    batch_attempts: int = 2,
    adaptive_split: bool = True,
    create_zip: bool = True,
    overwrite: bool = False,
) -> dict:
    """Classify a directory; reuse cached Frozen Policy when available and report actual API calls."""
    requested: str | int = int(batch_size) if str(batch_size).isdigit() else batch_size
    return _safe(
        "classify_directory",
        service.classify_directory,
        theme_package,
        input_path,
        output_dir,
        provider=provider,
        model_id=model_id,
        base_url=base_url,
        api_key_env=api_key_env,
        timeout=timeout,
        max_attempts=max_attempts,
        batch_size=requested,
        detail=detail,
        recursive=recursive,
        reference_attempts=reference_attempts,
        batch_attempts=batch_attempts,
        adaptive_split=adaptive_split,
        create_zip=create_zip,
        overwrite=overwrite,
    )


@mcp.tool()
def resume_classification(
    output_dir: str,
    provider: Literal["modelscope", "openai-compatible"] = "modelscope",
    base_url: str = "",
    api_key_env: str = "",
    timeout: int = 120,
    max_attempts: int = 2,
    reference_attempts: int = 2,
    batch_attempts: int = 2,
    adaptive_split: bool = True,
    create_zip: bool = True,
    recursive: bool = True,
) -> dict:
    """Resume a checkpoint; inject a compatible cached Policy if reference analysis had been interrupted."""
    return _safe(
        "resume_classification",
        service.resume_classification,
        output_dir,
        provider=provider,
        base_url=base_url,
        api_key_env=api_key_env,
        timeout=timeout,
        max_attempts=max_attempts,
        reference_attempts=reference_attempts,
        batch_attempts=batch_attempts,
        adaptive_split=adaptive_split,
        create_zip=create_zip,
        recursive=recursive,
    )


def main() -> None:
    transport = str(os.environ.get("RC_MCP_TRANSPORT") or "stdio").strip().casefold()
    if transport == "streamable-http":
        host = str(os.environ.get("RC_MCP_HOST") or "127.0.0.1")
        port = int(os.environ.get("RC_MCP_PORT") or "8000")
        mcp.run(transport="streamable-http", host=host, port=port)
        return
    if transport != "stdio":
        raise SystemExit("RC_MCP_TRANSPORT 仅支持 stdio 或 streamable-http。")
    mcp.run()


if __name__ == "__main__":
    main()
