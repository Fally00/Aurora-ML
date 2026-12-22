"""On-demand native Desktop Window launcher (pywebview -> Edge --app -> browser).

Opens Aurora's local authenticated dashboard as a dedicated borderless desktop app
window with 0 MB GUI RAM once closed. Never bundles Electron or Chromium.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import webbrowser
from pathlib import Path
from typing import Optional

from config import GUI_PROFILE_DIR

LOGGER = logging.getLogger(__name__)

_EDGE_CANDIDATES: tuple[str, ...] = (
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
)


def find_app_browser() -> Optional[str]:
    """Locate Microsoft Edge (built into Windows 10/11) or Chrome for `--app` mode."""
    for candidate in _EDGE_CANDIDATES:
        if os.path.exists(candidate):
            return candidate
    for name in ("msedge", "msedge.exe", "chrome", "chrome.exe"):
        found = shutil.which(name)
        if found:
            return found
    return None


def open_desktop_window(
    url: str,
    *,
    title: str = "Aurora Defender",
    width: int = 1280,
    height: int = 820,
    profile_dir: str | Path = GUI_PROFILE_DIR,
    blocking: bool = False,
) -> str:
    """Open Aurora's desktop GUI window. Returns backend used ('pywebview'|'edge_app'|'browser')."""
    if not url.startswith("http://127.0.0.1:"):
        raise ValueError(f"Refusing non-loopback GUI URL: {url!r}")

    # 1. Preferred when pywebview is installed: embedded WebView2 window
    if blocking:
        try:
            import webview

            webview.create_window(title, url, width=width, height=height, min_size=(920, 600), background_color="#0b1120")
            webview.start()
            return "pywebview"
        except ImportError:
            pass
        except Exception as exc:
            LOGGER.warning("pywebview failed (%s); falling back to Edge app window", exc)

    # 2. Built-in Windows 11 native Edge --app window (zero extra dependencies, isolated profile)
    browser = find_app_browser()
    if browser:
        prof = Path(profile_dir)
        prof.mkdir(parents=True, exist_ok=True)
        cmd = [
            browser,
            f"--app={url}",
            f"--window-size={width},{height}",
            f"--user-data-dir={prof}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
        ]
        try:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
            if blocking:
                proc.wait()
            return "edge_app"
        except OSError as exc:
            LOGGER.warning("Could not launch Edge app window (%s); falling back to default browser", exc)

    # 3. Last-resort fallback
    webbrowser.open(url, new=1)
    return "browser"
