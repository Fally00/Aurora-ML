<#
.SYNOPSIS
    Installs Aurora Defender (--onedir shipped bundle) for the current Windows user.
.DESCRIPTION
    Copies dist\Aurora to %LOCALAPPDATA%\Programs\Aurora, creates Start Menu shortcuts,
    adds Aurora to user PATH, and optionally enables silent System Tray autostart.
#>
param(
    [string]$SourceDir = "",
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA "Programs\Aurora"),
    [switch]$Autostart,
    [switch]$Launch
)

$ErrorActionPreference = "Stop"

if (-not $SourceDir) {
    if (Test-Path (Join-Path $PSScriptRoot "Aurora.exe")) {
        $SourceDir = $PSScriptRoot
    } else {
        $SourceDir = Join-Path (Split-Path $PSScriptRoot -Parent) "dist\Aurora"
    }
}

if (-not (Test-Path (Join-Path $SourceDir "Aurora.exe"))) {
    throw "Built bundle not found at $SourceDir. Run .\build_aurora.ps1 first or download a release archive."
}

# Stop any running instance cleanly before updating files (handles both old and new EXE names)
foreach ($stopper in @("aurora-cli.exe", "Aurora.exe")) {
    $p = Join-Path $InstallDir $stopper
    if (Test-Path $p) {
        & $p stop 2>$null | Out-Null
        Start-Sleep -Milliseconds 400
    }
}
Get-Process -Name "AuroraGUI","Aurora" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 400

if (Test-Path $InstallDir) {
    Remove-Item -Path $InstallDir -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
Copy-Item -Path (Join-Path $SourceDir "*") -Destination $InstallDir -Recurse -Force

# Add InstallDir to User PATH if not already present
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (-not $userPath) { $userPath = "" }
$parts = $userPath -split ";" | Where-Object { $_ -ne "" }
if ($parts -notcontains $InstallDir) {
    $newPath = ($parts + $InstallDir) -join ";"
    [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
}

# Create Start Menu shortcuts
$startMenu = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Aurora Defender"
New-Item -ItemType Directory -Force -Path $startMenu | Out-Null
$wsh = New-Object -ComObject WScript.Shell
$mainExe = Join-Path $InstallDir "Aurora.exe"

$scMain = $wsh.CreateShortcut((Join-Path $startMenu "Aurora Defender.lnk"))
$scMain.TargetPath = $mainExe
$scMain.IconLocation = "$mainExe,0"
$scMain.WorkingDirectory = $InstallDir
$scMain.Description = "Aurora Local ML Endpoint Defender"
$scMain.Save()

$scChat = $wsh.CreateShortcut((Join-Path $startMenu "Aurora-4B Assistant.lnk"))
$scChat.TargetPath = $mainExe
$scChat.Arguments = "--tab assistant"
$scChat.IconLocation = "$mainExe,0"
$scChat.WorkingDirectory = $InstallDir
$scChat.Description = "Aurora-4B Local Security Assistant"
$scChat.Save()

if ($Autostart) {
    $runKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run"
    Set-ItemProperty -Path $runKey -Name "AuroraDefender" -Value "`"$mainExe`" --tray-only"
}

Write-Host "Installed Aurora Defender to: $InstallDir"
Write-Host "  Desktop App : $mainExe"
Write-Host "  Terminal CLI: aurora-cli (added to User PATH)"
if ($Launch) {
    Start-Process -FilePath $mainExe
}
