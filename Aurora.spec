# Build on Windows with: pyinstaller --clean --noconfirm Aurora.spec
# Produces a fast --onedir shipped bundle in dist\Aurora\ containing:
#   - Aurora.exe      (windowless primary Desktop GUI & Win32 System Tray app)
#   - aurora-cli.exe  (console-subsystem CLI helper for PowerShell/cmd commands)
# Both share one _internal\ runtime with zero %TEMP% unpack lag.
import os
from PyInstaller.utils.hooks import collect_submodules

icon_path = os.path.join(SPECPATH, "installer", "aurora.ico")
icon_arg = icon_path if os.path.exists(icon_path) else None

hiddenimports = [
    "pynvml",
    "wmi",
    "rich",
    "textual",
    "PIL",
    "PIL.Image",
    "PIL.ImageDraw",
    "win32api",
    "win32con",
    "win32gui",
    "win32timezone",
    "win32evtlog",
    "win32event",
    "win32evtlogutil",
] + collect_submodules("textual") + collect_submodules("aurora")

datas = [
    ("Data/watcher_config.json", "Data"),
    ("aurora/gui/static/index.html", "aurora/gui/static"),
    ("aurora/gui/static/logo.png", "aurora/gui/static"),
]

excludes = ["tkinter", "matplotlib", "scipy", "sklearn", "torch", "transformers", "peft"]

gui_a = Analysis(
    ["aurora_desktop.py"],
    pathex=[SPECPATH],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=1,
)

cli_a = Analysis(
    ["aurora_cli.py"],
    pathex=[SPECPATH],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=1,
)

MERGE((gui_a, "Aurora", "Aurora"), (cli_a, "aurora-cli", "aurora-cli"))

gui_pyz = PYZ(gui_a.pure)
gui_exe = EXE(
    gui_pyz,
    gui_a.scripts,
    [],
    exclude_binaries=True,
    name="Aurora",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    icon=icon_arg,
)

cli_pyz = PYZ(cli_a.pure)
cli_exe = EXE(
    cli_pyz,
    cli_a.scripts,
    [],
    exclude_binaries=True,
    name="aurora-cli",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    icon=icon_arg,
)

coll = COLLECT(
    gui_exe,
    gui_a.binaries,
    gui_a.datas,
    cli_exe,
    cli_a.binaries,
    cli_a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="Aurora",
)
