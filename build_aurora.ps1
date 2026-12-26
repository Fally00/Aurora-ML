param(
    [string]$Version = "2.1.0"
)

$ErrorActionPreference = "Stop"

if ([System.Environment]::OSVersion.Platform -ne [System.PlatformID]::Win32NT) {
    throw "Build Aurora on Windows with a Windows Python environment."
}

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    $python = (Get-Command python -ErrorAction Stop).Source
}

# 0. Remove any stale legacy one-file dist\Aurora.exe so dist\ stays clean
$staleOneFile = Join-Path $PSScriptRoot "dist\Aurora.exe"
if (Test-Path $staleOneFile) {
    Remove-Item -Force $staleOneFile
}

# 1. Refresh optimized logo.png & multi-size aurora.ico from docs\Aurora.png
& $python -c "from pathlib import Path; from PIL import Image; from aurora.gui.tray import generate_shield_icon; src=Path('docs/Aurora.png'); dst=Path('aurora/gui/static/logo.png'); im=Image.open(src).convert('RGBA'); bb=im.getbbox(); im=im.crop(bb) if bb else im; s=int(max(im.size)*1.08); c=Image.new('RGBA',(s,s),(0,0,0,0)); c.paste(im,((s-im.width)//2,(s-im.height)//2),im); c.resize((256,256),Image.Resampling.LANCZOS).save(dst,optimize=True); generate_shield_icon('installer/aurora.ico', variant='brand')"
if ($LASTEXITCODE -ne 0) {
    throw "Failed to generate logo assets and installer/aurora.ico."
}

# 2. Build fast --onedir bundle (dist\Aurora\Aurora.exe + aurora-cli.exe)
& $python -m PyInstaller --clean --noconfirm (Join-Path $PSScriptRoot "Aurora.spec")
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller failed with exit code $LASTEXITCODE."
}

# Include helper install/uninstall scripts in the portable bundle
Copy-Item (Join-Path $PSScriptRoot "installer\install_aurora.ps1") (Join-Path $PSScriptRoot "dist\Aurora\install_aurora.ps1") -Force
Copy-Item (Join-Path $PSScriptRoot "installer\uninstall_aurora.ps1") (Join-Path $PSScriptRoot "dist\Aurora\uninstall_aurora.ps1") -Force

# 3. Package portable Windows x64 ZIP for independent download without installer
$portableZip = Join-Path $PSScriptRoot "dist\Aurora-$Version-win64-portable.zip"
if (Test-Path $portableZip) {
    Remove-Item -Force $portableZip
}
Compress-Archive -Path (Join-Path $PSScriptRoot "dist\Aurora\*") -DestinationPath $portableZip -CompressionLevel Optimal

Write-Host "Built fast --onedir bundle:"
Write-Host "  Desktop / Tray App : dist\Aurora\Aurora.exe"
Write-Host "  Console CLI Helper : dist\Aurora\aurora-cli.exe"
Write-Host "  Portable Archive   : dist\Aurora-$Version-win64-portable.zip"

# 4. Compile Inno Setup single-file Windows installer if ISCC.exe is installed
$iscc = Get-Command iscc -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
if (-not $iscc -and (Test-Path "C:\Program Files (x86)\Inno Setup 6\ISCC.exe")) {
    $iscc = "C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
}
if ($iscc) {
    & $iscc "/DMyAppVersion=$Version" (Join-Path $PSScriptRoot "installer\Aurora.iss")
    if ($LASTEXITCODE -ne 0) {
        throw "Inno Setup compilation failed with exit code $LASTEXITCODE."
    }
    Write-Host "  Windows Installer  : dist\Aurora-Setup-$Version.exe"
} else {
    Write-Host "Inno Setup (ISCC.exe) not found — install locally with: .\installer\install_aurora.ps1"
}
