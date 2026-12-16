<#
.SYNOPSIS
  Orbbec Gemini 2 3D Defect Detection Workflow Launcher (Windows / learning3d).

.EXAMPLES
  Fixed-station workflow (plan A, see docs/station_capture_guide.md):
  # Step 1: Capture the station dataset into data/raw/gland_side/ (L=lock colour, B=empty background)
  .\启动现场演示台_Gemini2.ps1 -Mode capture -Category gland_side -Station side

  # Step 2: Build the station model in models/gland_side/
  .\启动现场演示台_Gemini2.ps1 -Mode build -Category gland_side

  # Step 3: Launch Slide-13 live demo server + browser + Gemini 2 live shutter
  .\启动现场演示台_Gemini2.ps1 -Mode live -Category gland_side

  Old free-pose pipeline (tooth_refiner + RGBD-2B/FPFH): add -Legacy, e.g. -Category real_gemini2_hd -Legacy
#>
param(
    [ValidateSet("capture", "build", "live")]
    [string]$Mode = "capture",
    [string]$Category = "gland_side",
    [ValidateSet("side", "top")]
    [string]$Station = "side",
    [switch]$Legacy,
    [int]$Roi = 400,
    [ValidateSet("1080p", "720p", "opencv")]
    [string]$Backend = "1080p"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Py = "C:\Users\Dinking\miniconda3\envs\learning3d\python.exe"
if (-not (Test-Path $Py)) {
    throw "未找到 learning3d Python 解释器: $Py"
}

$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
Set-Location $RepoRoot

switch ($Mode) {
    "capture" {
        Write-Host "=== [1/3] 启动 Gemini 2 高清建库采集器 ($Backend, ROI=$Roi) -> data/raw/$Category ===" -ForegroundColor Cyan
        if ($Legacy) {
            & $Py scripts/capture_gemini2.py --backend $Backend --category $Category --roi $Roi --legacy-refiner
        } else {
            & $Py scripts/capture_gemini2.py --backend $Backend --category $Category --station $Station --roi $Roi
        }
    }
    "build" {
        if ($Legacy) {
            Write-Host "=== [2/3] 为 $Category 建立独立 RGBD-2B 正常特征库 -> models/$Category ===" -ForegroundColor Cyan
            & $Py scripts/build_custom_bank.py --category $Category
        } else {
            Write-Host "=== [2/3] 为 $Category 建立固定工位模型（RGB + 轮廓 + 高度）-> models/$Category ===" -ForegroundColor Cyan
            & $Py scripts/build_station_bank.py --category $Category
        }
    }
    "live" {
        $ModelDir = Join-Path $RepoRoot "models\$Category"
        $ModelFile = if ($Legacy) { "rgbd_v2_model.npz" } else { "station_model.npz" }
        if (-not (Test-Path (Join-Path $ModelDir $ModelFile))) {
            throw "未找到自采模型 $ModelDir\$ModelFile，请先执行 -Mode capture 和 -Mode build！"
        }
        $Engine = if ($Legacy) { "legacy" } else { "station" }
        $Inbox = Join-Path $RepoRoot "outputs\live_inbox"
        New-Item -ItemType Directory -Force -Path $Inbox | Out-Null

        Write-Host "=== [3/3] 启动第 13 页本地实时推理服务 ($Category) ===" -ForegroundColor Green
        $ServerProc = Start-Process -FilePath $Py `
            -ArgumentList "-m", "app.live_server", "--category", $Category, "--model-dir", "models/$Category", "--watch", "outputs/live_inbox", "--engine", $Engine `
            -WorkingDirectory $RepoRoot -PassThru

        Start-Sleep -Seconds 3
        Start-Process "http://127.0.0.1:8765/#s13"

        Write-Host "浏览器已打开第 13 页，即将弹出 Gemini 2 拍照窗（按空格键即可触发实时三维检测动画）..." -ForegroundColor Yellow
        try {
            if ($Legacy) {
                & $Py scripts/capture_gemini2.py --backend $Backend --live --category $Category --inbox outputs/live_inbox --roi $Roi --legacy-refiner
            } else {
                & $Py scripts/capture_gemini2.py --backend $Backend --live --category $Category --inbox outputs/live_inbox --roi $Roi
            }
        } finally {
            if ($ServerProc -and -not $ServerProc.HasExited) {
                Stop-Process -Id $ServerProc.Id -Force -ErrorAction SilentlyContinue
            }
        }
    }
}
