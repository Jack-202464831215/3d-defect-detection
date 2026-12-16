param(
    [string]$Uri = "",
    [string]$Category = "gland_side",
    [int]$Port = 8765
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RepoRoot

$Host.UI.RawUI.WindowTitle = "3D Defect Detection - Live Backend Server (:$Port)"

# Check if port is already listening so repeated clicks do not fail
$alreadyRunning = $false
try {
    $tcp = New-Object System.Net.Sockets.TcpClient
    $iar = $tcp.BeginConnect("127.0.0.1", $Port, $null, $null)
    if ($iar.AsyncWaitHandle.WaitOne(300, $false)) {
        $tcp.EndConnect($iar)
        $alreadyRunning = $true
    }
    $tcp.Close()
} catch {
    $alreadyRunning = $false
}

if ($alreadyRunning) {
    Write-Host "============================================================" -ForegroundColor Green
    Write-Host "  后端推理服务已在 http://127.0.0.1:$Port 运行中，无需重复启动。" -ForegroundColor Green
    Write-Host "============================================================" -ForegroundColor Green
    return
}

$PyCandidates = @(
    "C:\Users\Dinking\miniconda3\envs\learning3d\python.exe",
    (Join-Path $RepoRoot ".venv\Scripts\python.exe")
)
$Py = $PyCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Py) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { $Py = $cmd.Source }
}
if (-not $Py) {
    throw "未找到 Python 解释器（请确认 learning3d 或 .venv 环境存在）。"
}

$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"

$Inbox = Join-Path $RepoRoot "outputs\live_inbox"
New-Item -ItemType Directory -Force -Path $Inbox | Out-Null

$StationModel = Join-Path $RepoRoot "models\$Category\station_model.npz"
$ArgsList = @("-m", "app.live_server", "--port", "$Port", "--watch", "outputs/live_inbox")
if (Test-Path $StationModel) {
    $ArgsList += @("--category", $Category, "--model-dir", "models/$Category", "--engine", "station")
    Write-Host "=== 启动固定工位后端服务 ($Category / STATION-v1) on http://127.0.0.1:$Port ===" -ForegroundColor Cyan
} else {
    Write-Host "=== 启动默认多模态后端服务 (cable_gland / RGBD-2B) on http://127.0.0.1:$Port ===" -ForegroundColor Cyan
}

Write-Host "Python : $Py" -ForegroundColor DarkGray
Write-Host "WorkDir: $RepoRoot" -ForegroundColor DarkGray
Write-Host "按 Ctrl+C 可停止后端服务。" -ForegroundColor Yellow
Write-Host ""

& $Py @ArgsList
