from __future__ import annotations

from . import __version__


def main() -> int:
    print(f"Reference Classifier Core v{__version__}")
    print("Commands:")
    print("  reference-classifier-selftest   # offline installed-package self-test")
    print("  reference-classifier-smoke      # real ModelScope API smoke test")
    print("  reference-classifier-run        # theme package -> batch classify -> export")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
