#!/bin/bash
# run_tests.sh — sageattention 算子测试复现脚本（mars-hpcc-ops，风格对齐 torch/code/run_all.sh）
#
# 三轨：
#   [1] 轨 1 默认模式   python tests/test_sageattn.py                 期望 53/53 PASS
#   [2] 轨 1 FP8 强制   SAGE_ATTN_FORCE_FP8=1 python tests/test_sageattn.py  期望 54/54 PASS
#   [3] 轨 2 厂商 oracle bash tests/run_oracle_grid.sh（需厂商参照环境） 历史 18/18（修复后有意偏离，见 README）
#
# 环境变量（按需覆盖；脚本与日志中不落 IP/凭据/内网路径）：
#   REPO_DIR            sageattention-mars 源码仓根目录（含 tests/）        [必填]
#   VENV                安装了 sageattention 的 Python 环境（venv-sage）    [必填*]
#   PYTHON              直接指定 python 解释器（优先于 VENV 推导）          [可选]
#   HPCC_PATH           Mars HTHPCC SDK 根目录                             [默认 /opt/hpcc]
#   CUDA_VISIBLE_DEVICES 使用的 GPU 编号                                   [默认 0]
#   RUN_FORCE_FP8       =1 时加跑 FP8 强制路径                             [默认 1]
#   RUN_ORACLE          =1 时加跑轨 2（需 ORACLE_VENV）                    [默认 0]
#   ORACLE_VENV         厂商参照环境（venv-sage-vendor）                   [RUN_ORACLE=1 必填]
#   OUTDIR              结果输出目录                                       [默认 <repo>/results/<日期>]
# * VENV/PYTHON 至少其一可用。
set -u
set -o pipefail

: "${REPO_DIR:?set REPO_DIR to the sageattention-mars source checkout (contains tests/)}"
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export PATH="$HPCC_PATH/bin:$HPCC_PATH/htgpu_llvm/bin:$PATH"
export LD_LIBRARY_PATH="$HPCC_PATH/ompi/lib:$HPCC_PATH/lib64:$HPCC_PATH/lib:${LD_LIBRARY_PATH:-}"
: "${CUDA_VISIBLE_DEVICES:=0}"; export CUDA_VISIBLE_DEVICES
: "${RUN_FORCE_FP8:=1}"
: "${RUN_ORACLE:=0}"

if [ -n "${PYTHON:-}" ]; then PY="$PYTHON"
elif [ -n "${VENV:-}" ] && [ -x "${VENV}/bin/python" ]; then PY="${VENV}/bin/python"
else PY="$(command -v python3)"; fi

HERE="$(cd "$(dirname "$0")" && pwd)"
DATE="$(date +%F)"
OUTDIR="${OUTDIR:-$HERE/../results/$DATE}"
LOGDIR="$HERE/../logs/$DATE"
mkdir -p "$OUTDIR" "$LOGDIR"

# 隔离 venv 经 PYTHONPATH 复用主 torch 环境 site-packages（历史验证口径）；
# 如目标环境自足（wheel 已装齐依赖），置 NO_PYTHONPATH_BRIDGE=1 跳过。
if [ -z "${NO_PYTHONPATH_BRIDGE:-}" ] && [ -n "${TORCH_SITE:-}" ]; then
  export PYTHONPATH="${TORCH_SITE}${PYTHONPATH:+:$PYTHONPATH}"
fi

echo "=== sageattention [1] track1 default $(date '+%F %T') gpu=$CUDA_VISIBLE_DEVICES ===" | tee "$LOGDIR/track1-default-$DATE.log"
( cd "$REPO_DIR" && "$PY" tests/test_sageattn.py ) 2>"$OUTDIR/track1-default.stderr" | tee -a "$LOGDIR/track1-default-$DATE.log"
rc1=${PIPESTATUS[0]}

if [ "$RUN_FORCE_FP8" = "1" ]; then
  echo "=== sageattention [2] track1 FP8 forced ===" | tee "$LOGDIR/track1-fp8-$DATE.log"
  ( cd "$REPO_DIR" && SAGE_ATTN_FORCE_FP8=1 "$PY" tests/test_sageattn.py ) 2>"$OUTDIR/track1-fp8.stderr" | tee -a "$LOGDIR/track1-fp8-$DATE.log"
  rc2=${PIPESTATUS[0]}
else
  rc2=0
fi

if [ "$RUN_ORACLE" = "1" ]; then
  : "${ORACLE_VENV:?set ORACLE_VENV to the vendor-reference env (venv-sage-vendor) for track 2}"
  echo "=== sageattention [3] track2 vendor oracle ===" | tee "$LOGDIR/track2-oracle-$DATE.log"
  ( cd "$REPO_DIR" && PATH="${ORACLE_VENV}/bin:$PATH" "$PY" - <<'EOF'
import subprocess, sys
sys.exit(subprocess.call(["bash", "tests/run_oracle_grid.sh"]))
EOF
  ) 2>&1 | tee -a "$LOGDIR/track2-oracle-$DATE.log"
  rc3=${PIPESTATUS[0]}
else
  rc3=0
fi

# JSONL 汇总（每轨一行；轨内逐配置明细在日志中，grep "PASS\|FAIL" 提取）
{
  printf '{"track": "track1-default", "exit_code": %d, "log": "track1-default-%s.log"}\n' "$rc1" "$DATE"
  printf '{"track": "track1-fp8-forced", "exit_code": %d, "log": "track1-fp8-%s.log"}\n' "$rc2" "$DATE"
  printf '{"track": "track2-vendor-oracle", "exit_code": %d, "log": "track2-oracle-%s.log"}\n' "$rc3" "$DATE"
} > "$OUTDIR/sageattention.jsonl"

echo "=== summary ===" | tee -a "$LOGDIR/summary-$DATE.log"
echo "[1] track1 default   rc=$rc1  expected: TOTAL 53/53 PASS" | tee -a "$LOGDIR/summary-$DATE.log"
echo "[2] track1 FP8 forced rc=$rc2  expected: TOTAL 54/54 PASS" | tee -a "$LOGDIR/summary-$DATE.log"
echo "[3] track2 oracle    rc=$rc3  expected: f0542f7 18/18; post-fix intentional deviation (1/18)" | tee -a "$LOGDIR/summary-$DATE.log"
echo "stderr gate: track1-default=$(wc -c < "$OUTDIR/track1-default.stderr")B track1-fp8=$(wc -c < "$OUTDIR/track1-fp8.stderr")B (expect 0)" | tee -a "$LOGDIR/summary-$DATE.log"
echo "RUNTESTS-DONE sageattention rc=$((rc1 + rc2 + rc3))"
exit $((rc1 + rc2 + rc3))
