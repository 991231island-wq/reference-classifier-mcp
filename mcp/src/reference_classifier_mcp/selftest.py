from __future__ import annotations

import anyio

from .server import mcp


async def _check() -> list[str]:
    tools = await mcp.list_tools()
    names = sorted(tool.name for tool in tools)
    expected = sorted([
        "inspect_theme_package",
        "analyze_theme_package",
        "classify_images",
        "classify_directory",
        "resume_classification",
    ])
    if names != expected:
        raise RuntimeError(f"MCP tools mismatch: {names}")
    return names


def main() -> int:
    names = anyio.run(_check)
    print("[PASS] Reference Classifier MCP self-test")
    print("  ✓ MCPServer import")
    print("  ✓ 5 tools registered")
    for name in names:
        print(f"    - {name}")
    print("No network/API was used.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
