#!/bin/bash
# run_tests.sh — torchvision 功能验证复现脚本（mars-hpcc-ops，风格对齐 torch/code/run_all.sh）
#
# 运行 torchvision-mars 仓库根的功能验证脚本 test_torchvision_mars.py（10 项判过标准，见 README §3）。
# 前提：torchvision wheel（三扩展 _C/image/video_reader）已安装到目标 Python 环境；
#       VideoReader 项需 pyav（可选，缺失时该项 SKIP 而非 FAIL）。
#
# 环境变量（按需覆盖；脚本与日志中不落 IP/凭据/内网路径）：
#   REPO_DIR            torchvision-mars 源码仓根目录（含 test_torchvision_mars.py） [必填]
#   VENV                安装了 torchvision 的 Python 环境                    [必填*]
#   PYTHON              直接指定 python 解释器（优先于 VENV 推导）             [可选]
#   HPCC_PATH           Mars HTHPCC SDK 根目录                               [默认 /opt/hpcc]
#   TV_DEPS             第三方图像库前缀（libjpeg/libpng/libwebp/zlib）       [默认 $HOME/tv-deps]
#   CUDA_VISIBLE_DEVICES 使用的 GPU 编号                                     [默认 0]
#   OUTDIR              结果输出目录                                         [默认 <repo>/results/<日期>]
# * VENV/PYTHON 至少其一可用。
set -u
set -o pipefail

: "${REPO_DIR:?set REPO_DIR to the torchvision-mars source checkout (contains test_torchvision_mars.py)}"
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export PATH="$HPCC_PATH/bin:$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/ffmpeg/bin:${PATH:-}"
: "${CUDA_VISIBLE_DEVICES:=0}"; export CUDA_VISIBLE_DEVICES
: "${TV_DEPS:=$HOME/tv-deps}"

if [ -n "${PYTHON:-}" ]; then PY="$PYTHON"
elif [ -n "${VENV:-}" ] && [ -x "${VENV}/bin/python" ]; then PY="${VENV}/bin/python"
else PY="$(command -v python3)"; fi

# 运行期库路径：第三方图像库 + SDK ffmpeg + 工具链 + venv 内 torch/lib
for d in "$TV_DEPS/lib" "$HPCC_PATH/ffmpeg/lib" "$HPCC_PATH/ffmpeg/thirdparty/lib" \
         "$HPCC_PATH/htgpu_llvm/lib" "$HPCC_PATH/lib" "$HPCC_PATH/ompi/lib"; do
  [ -d "$d" ] && export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"
done
if [ -n "${VENV:-}" ]; then
  for d in "${VENV}"/lib/python3.*/site-packages/torch/lib; do
    [ -d "$d" ] && export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"
  done
fi

# 扩展加载预检（三扩展 .so）
"$PY" - <<'PYEOF' 2>&1 | tee /dev/stderr
import importlib, sys
mods = ["torchvision", "torchvision._C", "torchvision.image"]
try:
    import torchvision.video_reader
    mods.append("torchvision.video_reader")
except Exception as e:
    print("NOTE: video_reader not loadable (TORCHVISION_USE_FFMPEG=0 build?):", e)
for m in mods:
    importlib.import_module(m)
    print("load ok:", m)
PYEOF

HERE="$(cd "$(dirname "$0")" && pwd)"
DATE="$(date +%F)"
OUTDIR="${OUTDIR:-$HERE/../results/$DATE}"
LOGDIR="$HERE/../logs/$DATE"
mkdir -p "$OUTDIR" "$LOGDIR"
LOG="$LOGDIR/test_torchvision_mars-$DATE.log"
JSONL="$OUTDIR/torchvision.jsonl"

echo "=== torchvision functional tests $(date '+%F %T') gpu=$CUDA_VISIBLE_DEVICES ===" | tee "$LOG"
( cd "$REPO_DIR" && "$PY" test_torchvision_mars.py ) 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}

{
  printf '{"suite": "test_torchvision_mars", "exit_code": %d, "expected": "10/10", "log": "test_torchvision_mars-%s.log"}\n' "$rc" "$DATE"
} > "$JSONL"
grep -E "PASS|FAIL|SKIP|diff" "$LOG" | tail -30 >> "$JSONL" 2>/dev/null || true

echo "=== summary ===" | tee -a "$LOG"
grep -E "PASS|FAIL|SKIP" "$LOG" | tail -15 | tee -a "$LOG"
echo "expected (historical, AGENTS.md): 10/10 — nms/roi_align fwd+bwd/ps_roi/deform_conv/resize/decode_jpeg CPU+GPU/VideoReader/resnet18" | tee -a "$LOG"
echo "nvjpeg gate: mean<=3 & p99<=16 (not max) — hcjpeg YUV->RGB local diffs on extreme pixels are expected" | tee -a "$LOG"
echo "RUNTESTS-DONE torchvision rc=$rc"
exit "$rc"
