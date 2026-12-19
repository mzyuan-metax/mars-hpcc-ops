#!/bin/bash
# run_tests.sh — apex 功能验证复现脚本（mars-hpcc-ops，风格对齐 torch/code/run_all.sh）
#
# 运行 apex-mars 仓库根的功能验证脚本 test_apex_mars.py（6 项判过标准，见 README §3）。
# 前提：apex wheel 已安装到目标 Python 环境（12 扩展 .so）。
#
# 环境变量（按需覆盖；脚本与日志中不落 IP/凭据/内网路径）：
#   REPO_DIR            apex-mars 源码仓根目录（含 test_apex_mars.py）   [必填]
#   VENV                安装了 apex 的 Python 环境                      [必填*]
#   PYTHON              直接指定 python 解释器（优先于 VENV 推导）        [可选]
#   HPCC_PATH           Mars HTHPCC SDK 根目录                          [默认 /opt/hpcc]
#   CUDA_VISIBLE_DEVICES 使用的 GPU 编号                                [默认 0]
#   OUTDIR              结果输出目录                                    [默认 <repo>/results/<日期>]
# * VENV/PYTHON 至少其一可用。
set -u
set -o pipefail

: "${REPO_DIR:?set REPO_DIR to the apex-mars source checkout (contains test_apex_mars.py)}"
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export PATH="$HPCC_PATH/bin:$HPCC_PATH/htgpu_llvm/bin:$PATH"
: "${CUDA_VISIBLE_DEVICES:=0}"; export CUDA_VISIBLE_DEVICES

if [ -n "${PYTHON:-}" ]; then PY="$PYTHON"
elif [ -n "${VENV:-}" ] && [ -x "${VENV}/bin/python" ]; then PY="${VENV}/bin/python"
else PY="$(command -v python3)"; fi

# 运行期库路径（SDK + venv 内 torch/lib）
if [ -n "${VENV:-}" ] && [ -d "${VENV}/lib" ]; then
  for d in "${VENV}"/lib/python3.*/site-packages/torch/lib; do
    [ -d "$d" ] && export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"
  done
fi
export LD_LIBRARY_PATH="$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:${LD_LIBRARY_PATH:-}"

HERE="$(cd "$(dirname "$0")" && pwd)"
DATE="$(date +%F)"
OUTDIR="${OUTDIR:-$HERE/../results/$DATE}"
LOGDIR="$HERE/../logs/$DATE"
mkdir -p "$OUTDIR" "$LOGDIR"
LOG="$LOGDIR/test_apex_mars-$DATE.log"
JSONL="$OUTDIR/apex.jsonl"

echo "=== apex functional tests $(date '+%F %T') gpu=$CUDA_VISIBLE_DEVICES ===" | tee "$LOG"
( cd "$REPO_DIR" && "$PY" test_apex_mars.py ) 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}

# 结果 JSONL（脚本为单文件功能验证：整轮一行 + 逐判过项 grep 提取）
{
  printf '{"suite": "test_apex_mars", "exit_code": %d, "expected": "6/6", "log": "test_apex_mars-%s.log"}\n' "$rc" "$DATE"
} > "$JSONL"
grep -E "PASS|FAIL|max\|diff\||diff" "$LOG" | tail -20 >> "$JSONL" 2>/dev/null || true

echo "=== summary ===" | tee -a "$LOG"
grep -E "PASS|FAIL" "$LOG" | tail -10 | tee -a "$LOG"
echo "expected (historical, AGENTS.md): 6/6 — FusedLayerNorm fwd/bwd fp16 + fwd fp32, FusedRMSNorm fwd fp16, FusedAdam 20-step, FusedSGD 20-step"
echo "known gaps (not tested here): group_norm_cuda / fast_layer_norm (toolchain 'l' constraint), grouped_gemm/fused_swiglu (out of scope), syncbn (needs multi-GPU dist)" | tee -a "$LOG"
echo "RUNTESTS-DONE apex rc=$rc"
exit "$rc"
