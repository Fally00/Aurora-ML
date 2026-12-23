"""Zero-bloat native Windows System Tray icon using Win32 APIs (pywin32 + Pillow)."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable, Optional

from PIL import Image, ImageDraw

from config import DATA_DIR

LOGGER = logging.getLogger(__name__)

# Status palette for the Aurora shield icon
_STATUS_COLORS: dict[str, tuple[str, str]] = {
    "normal": ("#10b981", "#064e3b"),   # emerald green
    "warning": ("#f59e0b", "#78350f"),  # amber
    "critical": ("#ef4444", "#7f1d1d"), # crimson
    "brand": ("#38bdf8", "#0c4a6e"),    # Aurora cyan-blue
}


def _bundled_logo_path() -> Optional[Path]:
    """Locate the optimized bundled Aurora logo PNG (works in source & frozen builds)."""
    candidate = Path(__file__).resolve().parent / "static" / "logo.png"
    if candidate.exists():
        return candidate
    repo_logo = Path(__file__).resolve().parents[2] / "docs" / "Aurora.png"
    return repo_logo if repo_logo.exists() else None


def generate_shield_icon(
    path: str | Path,
    *,
    variant: str = "brand",
    sizes: tuple[int, ...] = (16, 24, 32, 48, 64, 128, 256),
) -> Path:
    """Render a crisp multi-resolution Aurora `.ico` from the custom logo (with status dot for tray)."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    primary, dark = _STATUS_COLORS.get(variant, _STATUS_COLORS["brand"])

    logo_src = _bundled_logo_path()
    if logo_src is not None:
        base = Image.open(logo_src).convert("RGBA")
        if base.size != (256, 256):
            bbox = base.getbbox()
            if bbox:
                base = base.crop(bbox)
            side = int(max(base.size) * 1.08)
            canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
            canvas.paste(base, ((side - base.width) // 2, (side - base.height) // 2), base)
            base = canvas.resize((256, 256), Image.Resampling.LANCZOS)
        if variant in ("normal", "warning", "critical"):
            draw = ImageDraw.Draw(base)
            # Subtle high-contrast status dot in bottom-right corner for system tray readability
            draw.ellipse((166, 166, 250, 250), fill="#070c16")
            draw.ellipse((176, 176, 240, 240), fill=primary)
    else:
        base = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
        draw = ImageDraw.Draw(base)
        outer = [(128, 16), (224, 52), (212, 150), (128, 240), (44, 150), (32, 52)]
        inner = [(128, 36), (204, 66), (194, 144), (128, 218), (62, 144), (52, 66)]
        draw.polygon(outer, fill=primary)
        draw.polygon(inner, fill=dark)
        draw.line([(88, 168), (128, 76), (168, 168)], fill="#f8fafc", width=18, joint="curve")
        draw.line([(104, 140), (152, 140)], fill=primary, width=14)

    base.save(dest, format="ICO", sizes=[(s, s) for s in sizes])
    return dest


class WindowsTrayIcon:
    """Native Win32 Shell_NotifyIcon tray controller (no pystray/Qt/Electron needed)."""

    _WM_TRAY = 0x0400 + 20
    _ID_OPEN = 1001
    _ID_CHAT = 1002
    _ID_MODE_OBSERVE = 1010
    _ID_MODE_ASSIST = 1011
    _ID_MODE_AUTO = 1012
    _ID_PANIC = 1020
    _ID_QUIT = 1099

    def __init__(
        self,
        *,
        on_open_dashboard: Callable[[], Any],
        on_open_chat: Callable[[], Any],
        on_set_mode: Callable[[str], Any],
        on_panic: Callable[[], Any],
        on_quit: Callable[[], Any],
        status_provider: Optional[Callable[[], tuple[str, str]]] = None,
        icon_dir: str | Path = DATA_DIR,
    ) -> None:
        self._on_open_dashboard = on_open_dashboard
        self._on_open_chat = on_open_chat
        self._on_set_mode = on_set_mode
        self._on_panic = on_panic
        self._on_quit = on_quit
        self._status_provider = status_provider or (lambda: ("normal", "Aurora Defender — Running"))
        self._icon_dir = Path(icon_dir) / "icons"
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._hwnd: Optional[int] = None

    def start(self) -> bool:
        """Start the Win32 tray icon message loop on a background thread."""
        if os.name != "nt":
            return False
        try:
            import win32con  # noqa: F401
            import win32gui  # noqa: F401
        except ImportError:
            LOGGER.debug("pywin32 not available; skipping Windows tray icon")
            return False

        self._thread = threading.Thread(target=self._run_loop, name="aurora-tray", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop_event.set()
        if os.name == "nt" and self._hwnd is not None:
            try:
                import win32con
                import win32gui

                win32gui.PostMessage(self._hwnd, win32con.WM_CLOSE, 0, 0)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _run_loop(self) -> None:
        import win32api
        import win32con
        import win32gui

        icons: dict[str, Path] = {}
        logo_src = _bundled_logo_path()
        logo_mtime = logo_src.stat().st_mtime if logo_src is not None else 0.0
        for variant in ("normal", "warning", "critical", "brand"):
            ico_path = self._icon_dir / f"aurora_{variant}.ico"
            if ico_path.exists() and ico_path.stat().st_size > 0 and ico_path.stat().st_mtime >= logo_mtime:
                icons[variant] = ico_path
            else:
                icons[variant] = generate_shield_icon(ico_path, variant=variant)

        hicons: dict[str, int] = {}
        for variant, ico_path in icons.items():
            hicons[variant] = win32gui.LoadImage(
                0,
                str(ico_path),
                win32con.IMAGE_ICON,
                0,
                0,
                win32con.LR_LOADFROMFILE | win32con.LR_DEFAULTSIZE,
            )

        class_name = f"AuroraTrayWindow_{os.getpid()}"
        tray = self
        current_variant = "normal"

        def _show_menu(hwnd: int) -> None:
            menu = win32gui.CreatePopupMenu()
            win32gui.AppendMenu(menu, win32con.MF_STRING, tray._ID_OPEN, "Open Aurora Dashboard")
            win32gui.AppendMenu(menu, win32con.MF_STRING, tray._ID_CHAT, "Open Aurora-4B Assistant")
            win32gui.AppendMenu(menu, win32con.MF_SEPARATOR, 0, "")
            win32gui.AppendMenu(menu, win32con.MF_STRING, tray._ID_MODE_OBSERVE, "Mode: OBSERVE")
            win32gui.AppendMenu(menu, win32con.MF_STRING, tray._ID_MODE_ASSIST, "Mode: ASSIST")
            win32gui.AppendMenu(menu, win32con.MF_STRING, tray._ID_MODE_AUTO, "Mode: AUTO")
            win32gui.AppendMenu(menu, win32con.MF_SEPARATOR, 0, "")
            win32gui.AppendMenu(menu, win32con.MF_STRING, tray._ID_QUIT, "Quit Aurora")
            pos = win32gui.GetCursorPos()
            win32gui.SetForegroundWindow(hwnd)
            win32gui.TrackPopupMenu(menu, win32con.TPM_LEFTALIGN, pos[0], pos[1], 0, hwnd, None)
            win32gui.PostMessage(hwnd, win32con.WM_NULL, 0, 0)
            win32gui.DestroyMenu(menu)

        def _wnd_proc(hwnd: int, msg: int, wparam: int, lparam: int) -> int:
            if msg == tray._WM_TRAY:
                if lparam == win32con.WM_LBUTTONDBLCLK:
                    threading.Thread(target=tray._on_open_dashboard, daemon=True).start()
                elif lparam == win32con.WM_RBUTTONUP:
                    _show_menu(hwnd)
                return 0
            if msg == win32con.WM_COMMAND:
                cmd = win32api.LOWORD(wparam)
                if cmd == tray._ID_OPEN:
                    threading.Thread(target=tray._on_open_dashboard, daemon=True).start()
                elif cmd == tray._ID_CHAT:
                    threading.Thread(target=tray._on_open_chat, daemon=True).start()
                elif cmd == tray._ID_MODE_OBSERVE:
                    threading.Thread(target=tray._on_set_mode, args=("observe",), daemon=True).start()
                elif cmd == tray._ID_MODE_ASSIST:
                    threading.Thread(target=tray._on_set_mode, args=("assist",), daemon=True).start()
                elif cmd == tray._ID_MODE_AUTO:
                    threading.Thread(target=tray._on_set_mode, args=("auto",), daemon=True).start()
                elif cmd == tray._ID_PANIC:
                    threading.Thread(target=tray._on_panic, daemon=True).start()
                elif cmd == tray._ID_QUIT:
                    threading.Thread(target=tray._on_quit, daemon=True).start()
                return 0
            if msg == win32con.WM_TIMER:
                nonlocal current_variant
                try:
                    variant, tip = tray._status_provider()
                    if variant not in hicons:
                        variant = "normal"
                    if variant != current_variant:
                        current_variant = variant
                    nid = (
                        hwnd,
                        0,
                        win32gui.NIF_ICON | win32gui.NIF_TIP,
                        tray._WM_TRAY,
                        hicons[variant],
                        tip[:120],
                    )
                    win32gui.Shell_NotifyIcon(win32gui.NIM_MODIFY, nid)
                except Exception:
                    pass
                return 0
            if msg == win32con.WM_CLOSE:
                win32gui.DestroyWindow(hwnd)
                return 0
            if msg == win32con.WM_DESTROY:
                try:
                    win32gui.Shell_NotifyIcon(win32gui.NIM_DELETE, (hwnd, 0))
                except Exception:
                    pass
                win32gui.PostQuitMessage(0)
                return 0
            return win32gui.DefWindowProc(hwnd, msg, wparam, lparam)

        wc = win32gui.WNDCLASS()
        wc.hInstance = win32api.GetModuleHandle(None)
        wc.lpszClassName = class_name
        wc.lpfnWndProc = _wnd_proc
        try:
            win32gui.RegisterClass(wc)
        except Exception:
            pass

        hwnd = win32gui.CreateWindow(
            class_name,
            "AuroraTray",
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            wc.hInstance,
            None,
        )
        self._hwnd = hwnd
        nid = (
            hwnd,
            0,
            win32gui.NIF_ICON | win32gui.NIF_MESSAGE | win32gui.NIF_TIP,
            self._WM_TRAY,
            hicons["normal"],
            "Aurora Defender — Active",
        )
        win32gui.Shell_NotifyIcon(win32gui.NIM_ADD, nid)
        win32gui.SetTimer(hwnd, 1, 2000, None)
        try:
            win32gui.PumpMessages()
        finally:
            self._hwnd = None
            for handle in hicons.values():
                try:
                    win32gui.DestroyIcon(handle)
                except Exception:
                    pass
