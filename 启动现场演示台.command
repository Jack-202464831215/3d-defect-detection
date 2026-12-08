#!/usr/bin/env bash
set -euo pipefail

# 切换到项目根目录（支持在 Finder 中直接双击启动）
cd "$(dirname "$0")"

PORT="${PORT:-8765}"
CATEGORY="${CATEGORY:-cable_gland}"
WATCH_DIR="${WATCH_DIR:-outputs/live_inbox}"
URL_DEMO="http://127.0.0.1:${PORT}/#s13"
URL_COVER="http://127.0.0.1:${PORT}/"

NO_OPEN=0
for arg in "$@"; do
  if [[ "$arg" == "--no-open" ]]; then
    NO_OPEN=1
  fi
done

# 自动寻找可用 Python 环境（优先 3d-fpfh Conda 环境）
PYTHON_BIN=""
for cand in \
  "/opt/anaconda3/envs/3d-fpfh/bin/python3" \
  "$HOME/anaconda3/envs/3d-fpfh/bin/python3" \
  "$HOME/miniconda3/envs/3d-fpfh/bin/python3" \
  ".venv/bin/python3" \
  "$(command -v python3 || true)"; do
  if [[ -n "$cand" && -x "$cand" ]]; then
    PYTHON_BIN="$cand"
    break
  fi
done

if [[ -z "$PYTHON_BIN" ]]; then
  echo "[错误] 未找到可用的 Python 解释器，请先安装环境。"
  exit 1
fi

echo "============================================================"
echo "  3D 缺陷检测 · 现场实拍与点云重建动画演示台"
echo "============================================================"
echo "  Python  : $PYTHON_BIN"
echo "  类别模型: $CATEGORY"
echo "  监听目录: $WATCH_DIR"
echo "  从封面看: $URL_COVER"
echo "  直达演示: $URL_DEMO"
echo "============================================================"

# 若服务已经在运行，直接打开浏览器并退出
if curl -sf "http://127.0.0.1:${PORT}/api/health" >/dev/null 2>&1; then
  echo "[提示] 检测到本地推理服务已在端口 ${PORT} 运行，直接打开演示台..."
  if [[ "$NO_OPEN" -eq 0 ]] && command -v open >/dev/null 2>&1; then
    open "$URL_DEMO"
  fi
  exit 0
fi

# 后台等待服务就绪后自动弹出默认浏览器（第 13 页）
if [[ "$NO_OPEN" -eq 0 ]] && command -v open >/dev/null 2>&1; then
  (
    for _ in $(seq 1 60); do
      if curl -sf "http://127.0.0.1:${PORT}/api/health" >/dev/null 2>&1; then
        open "$URL_DEMO"
        exit 0
      fi
      sleep 0.5
    done
  ) &
fi

echo "[启动中] 正在加载 RGBD-2B 与 FPFH-v2.1 模型（约 3~5 秒），按 Ctrl+C 可关闭服务..."
exec env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  "$PYTHON_BIN" -m app.live_server \
  --port "$PORT" \
  --category "$CATEGORY" \
  --watch "$WATCH_DIR"
