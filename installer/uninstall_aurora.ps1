<#
.SYNOPSIS
    Cleanly uninstalls Aurora Defender from the current Windows user profile.
#>
param(
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA "Programs\Aurora"),
    [switch]$PurgeData
)

$ErrorActionPreference = "Stop"

$cli = Join-Path $InstallDir "aurora-cli.exe"
if (Test-Path $cli) {
    & $cli stop 2>$null | Out-Null
    Start-Sleep -Milliseconds 600
}
Get-Process -Name "AuroraGUI","Aurora" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue

# Remove autostart registry entry
$runKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run"
if (Test-Path $runKey) {
    Remove-ItemProperty -Path $runKey -Name "AuroraDefender" -ErrorAction SilentlyContinue
}

# Remove Start Menu shortcuts
$startMenu = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Aurora Defender"
if (Test-Path $startMenu) {
    Remove-Item -Path $startMenu -Recurse -Force
}

# Remove from User PATH
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($userPath) {
    $filtered = ($userPath -split ";" | Where-Object { $_ -and $_.TrimEnd("\") -ine $InstallDir.TrimEnd("\") }) -join ";"
    [Environment]::SetEnvironmentVariable("Path", $filtered, "User")
}

if (Test-Path $InstallDir) {
    Remove-Item -Path $InstallDir -Recurse -Force
}

if ($PurgeData) {
    $dataRoot = Join-Path $env:LOCALAPPDATA "Aurora"
    if (Test-Path $dataRoot) {
        Remove-Item -Path $dataRoot -Recurse -Force
    }
}

Write-Host "Uninstalled Aurora Defender."
