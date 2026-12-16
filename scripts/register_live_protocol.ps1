$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Launcher = Join-Path $RepoRoot "scripts\launch_live_server.ps1"
if (-not (Test-Path $Launcher)) {
    throw "未找到启动脚本: $Launcher"
}

$Scheme = "defect3d-live"
$BaseKey = "HKCU:\Software\Classes\$Scheme"
$CmdKey = "$BaseKey\shell\open\command"

New-Item -Path $CmdKey -Force | Out-Null
Set-ItemProperty -Path $BaseKey -Name "(default)" -Value "URL:3D Defect Detection Live Backend Launcher"
Set-ItemProperty -Path $BaseKey -Name "URL Protocol" -Value ""

$Command = "powershell.exe -NoExit -ExecutionPolicy Bypass -File `"$Launcher`" -Uri `"%1`""
Set-ItemProperty -Path $CmdKey -Name "(default)" -Value $Command

Write-Host "Registered protocol: ${Scheme}://" -ForegroundColor Green
Write-Host "Command: $Command" -ForegroundColor Cyan
