<#
.SYNOPSIS
    One-line independent Windows installer for Aurora Defender (no Python or Git required).
.DESCRIPTION
    Downloads the latest official Aurora-ML Windows x64 portable release from GitHub Releases,
    verifies its SHA-256 checksum against SHA256SUMS.txt, installs it to
    %LOCALAPPDATA%\Programs\Aurora, creates Start Menu shortcuts, and adds aurora-cli to PATH.
.EXAMPLE
    irm https://raw.githubusercontent.com/Fally00/Aurora-ML/main/installer/get-aurora.ps1 | iex
#>
param(
    [string]$Repo = "Fally00/Aurora-ML",
    [string]$Version = "latest",
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA "Programs\Aurora"),
    [switch]$Autostart,
    [switch]$Launch
)

$ErrorActionPreference = "Stop"

if ([System.Environment]::OSVersion.Platform -ne [System.PlatformID]::Win32NT) {
    throw "Aurora Defender requires Windows 10/11 (64-bit)."
}
if (-not [Environment]::Is64BitOperatingSystem) {
    throw "Aurora Defender requires a 64-bit Windows operating system."
}

[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$apiUrl = if ($Version -eq "latest") {
    "https://api.github.com/repos/$Repo/releases/latest"
} else {
    $tag = if ($Version.StartsWith("v")) { $Version } else { "v$Version" }
    "https://api.github.com/repos/$Repo/releases/tags/$tag"
}

Write-Host "Fetching Aurora Defender release metadata from GitHub ($Repo / $Version)..." -ForegroundColor Cyan
$release = Invoke-RestMethod -Uri $apiUrl -Headers @{ "User-Agent" = "Aurora-Installer/2.0" }
$tagName = [string]$release.tag_name

$zipAsset = $release.assets | Where-Object { $_.name -like "Aurora-*-win64-portable.zip" } | Select-Object -First 1
if (-not $zipAsset) {
    throw "Could not find a Windows portable ZIP asset in release $tagName."
}
$sumsAsset = $release.assets | Where-Object { $_.name -eq "SHA256SUMS.txt" } | Select-Object -First 1

$tmpRoot = Join-Path ([IO.Path]::GetTempPath()) ("aurora-install-" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Force -Path $tmpRoot | Out-Null

try {
    $zipPath = Join-Path $tmpRoot $zipAsset.name
    Write-Host "Downloading $($zipAsset.name) ($tagName)..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri $zipAsset.browser_download_url -OutFile $zipPath -UseBasicParsing

    if ($sumsAsset) {
        $sumsPath = Join-Path $tmpRoot "SHA256SUMS.txt"
        Invoke-WebRequest -Uri $sumsAsset.browser_download_url -OutFile $sumsPath -UseBasicParsing
        $expectedLine = Get-Content $sumsPath | Where-Object { $_ -match [regex]::Escape($zipAsset.name) } | Select-Object -First 1
        if (-not $expectedLine) {
            throw "SHA256SUMS.txt does not contain an entry for $($zipAsset.name)."
        }
        $expectedHash = ($expectedLine.Trim() -split "\s+")[0].ToLowerInvariant()
        $actualHash = (Get-FileHash -Path $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actualHash -ne $expectedHash) {
            throw "SHA-256 mismatch for $($zipAsset.name)! Expected $expectedHash, got $actualHash."
        }
        Write-Host "SHA-256 verified: $($actualHash.Substring(0, 16))..." -ForegroundColor Green
    } else {
        Write-Warning "SHA256SUMS.txt not found on release $tagName; skipping digest check."
    }

    $extractDir = Join-Path $tmpRoot "bundle"
    Write-Host "Extracting package..." -ForegroundColor Cyan
    Expand-Archive -Path $zipPath -DestinationPath $extractDir -Force

    $bundleInstall = Join-Path $extractDir "install_aurora.ps1"
    if (Test-Path $bundleInstall) {
        $installArgs = @{
            SourceDir  = $extractDir
            InstallDir = $InstallDir
        }
        if ($Autostart) { $installArgs["Autostart"] = $true }
        if ($Launch) { $installArgs["Launch"] = $true }
        & $bundleInstall @installArgs
    } else {
        throw "Extracted archive is missing install_aurora.ps1."
    }

    Write-Host ""
    Write-Host "Aurora Defender $tagName is ready!" -ForegroundColor Green
    Write-Host "  Launch from Start Menu : Aurora Defender"
    Write-Host "  Launch from Terminal   : Aurora.exe"
    Write-Host "  CLI Helper             : aurora-cli --help"
    Write-Host "  Optional GPU Assistant : aurora-cli llm status"
} finally {
    if (Test-Path $tmpRoot) {
        Remove-Item -Path $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}
