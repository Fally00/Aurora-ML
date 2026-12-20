"""Module entry point so Aurora can be invoked via ``python -m aurora``."""

from __future__ import annotations

from aurora_cli import main

if __name__ == "__main__":
    raise SystemExit(main())
