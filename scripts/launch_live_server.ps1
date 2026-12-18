param(
    [string]$Uri = "",
    [string]$Category = "gland_side",
    [int]$Port = 8765,
    [ValidateSet("1080p", "720p", "opencv")]
    [string]$Backend = "1080p",
    [int]$Roi = 400,
    [switch]$NoCamera
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location -LiteralPath $RepoRoot

$Host.UI.RawUI.WindowTitle = "3D Defect Detection - Live Backend Server (:$Port)"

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

$StationModel = Join-Path $RepoRoot "models\$Category\station_model.npz"

# 固定工位模式下，另开一个窗口运行 Gemini 2 实拍取景（与 启动现场演示台_Gemini2.ps1 -Mode live 相同参数）。
# 后端只负责监听 outputs/live_inbox；不启动取景窗口，页面就永远等不到相机图像。
function Start-CameraWindow {
    if ($NoCamera) { return }
    if (-not (Test-Path $StationModel)) {
        Write-Host "[相机] 未找到 $StationModel，非固定工位模式，不启动 Gemini 2 取景窗口。" -ForegroundColor DarkYellow
        return
    }
    $running = @(
        Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
            Where-Object { $_.CommandLine -like "*capture_gemini2.py*--live*" }
    )
    if ($running.Count -gt 0) {
        Write-Host "[相机] Gemini 2 取景窗口已在运行 (PID $($running[0].ProcessId))，不重复打开。" -ForegroundColor Green
        return
    }
    $PyEsc = $Py.Replace("'", "''")
    $RootEsc = $RepoRoot.Replace("'", "''")
    $CaptureCmd = "`$Host.UI.RawUI.WindowTitle = 'Gemini 2 Live Camera ($Category)'; Set-Location -LiteralPath '$RootEsc'; & '$PyEsc' scripts/capture_gemini2.py --backend $Backend --live --category $Category --inbox outputs/live_inbox --roi $Roi"
    try {
        Start-Process -FilePath "powershell.exe" -WorkingDirectory $RepoRoot `
            -ArgumentList @("-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $CaptureCmd) | Out-Null
        Write-Host "[相机] 已在新窗口打开 Gemini 2 取景（空格=拍照检测，Q=退出）。若该窗口提示未检测到相机，请检查 USB 3.0 连接。" -ForegroundColor Cyan
    } catch {
        Write-Host "[相机] 取景窗口启动失败：$($_.Exception.Message)。后端照常启动，可手动运行：" -ForegroundColor Red
        Write-Host "  & '$Py' scripts/capture_gemini2.py --backend $Backend --live --category $Category --inbox outputs/live_inbox --roi $Roi" -ForegroundColor Red
    }
}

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
    Start-CameraWindow
    Start-Sleep -Seconds 2
    exit 0
}

$Inbox = Join-Path $RepoRoot "outputs\live_inbox"
New-Item -ItemType Directory -Force -Path $Inbox | Out-Null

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

Start-CameraWindow

& $Py @ArgsList
