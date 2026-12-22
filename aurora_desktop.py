"""Windowless primary Desktop & System Tray entrypoint for Aurora.exe."""

from __future__ import annotations

import argparse
import sys

import aurora_cli
from aurora.response.policy import OperatingMode


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0].lower() == "stop":
        return aurora_cli.cmd_stop()

    parser = argparse.ArgumentParser(prog="Aurora", description="Aurora Defender Desktop & System Tray")
    parser.add_argument("--tray-only", action="store_true", help="start minimized to Windows system tray")
    parser.add_argument(
        "--tab",
        choices=["overview", "incidents", "activity", "assistant", "system"],
        default="overview",
    )
    parser.add_argument("--mode", choices=["observe", "assist", "auto"], default="observe")
    args = parser.parse_args(raw)

    aurora_cli._configure_logging(dashboard=True)
    mode_val: OperatingMode = str(args.mode).upper()  # type: ignore[assignment]
    return aurora_cli.run(
        quiet=True,
        tray=True,
        open_gui=not args.tray_only,
        tab=str(args.tab),
        mode=mode_val,
    )


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
