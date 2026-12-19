#!/bin/bash
# run_tests.sh — qwen-sparse-attn 算子测试复现（Mars HTHPCC 真卡）
# 内容：① tests/test_qsa_mars.py（11 用例：FP32 参考 + 不变量）
#       ②（可选，VENDOR_ORACLE=1 且厂商 venv 存在）厂商 oracle 三方对比
# 用法：bash run_tests.sh
# 可覆盖环境变量（不含 IP/凭据/内网绝对路径）：
#   VENV    测试 venv（默认 $HOME/venv-qsa）
#   TREE    移植仓库源码树根（默认 $HOME/qwen-sparse-attn-mars）
#   HPCC_PATH  Mars SDK 根（默认 /opt/hpcc）
#   OUTDIR  结果/日志输出目录（默认 ./out-qwen-sparse-attn）
#   VENDOR_VENV  厂商参照 venv（默认 $HOME/venv-qsa-vendor）
#   BASE_VENV    torch/hcTriton 基座 venv（默认 $HOME/fa-venv，PYTHONPATH 注入）
set -u

VENV=${VENV:-$HOME/venv-qsa}
TREE=${TREE:-$HOME/qwen-sparse-attn-mars}
VENDOR_VENV=${VENDOR_VENV:-$HOME/venv-qsa-vendor}
BASE_VENV=${BASE_VENV:-$HOME/fa-venv}
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export PATH=$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64:${LD_LIBRARY_PATH:-}
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTHONPATH=$BASE_VENV/lib/python3.12/site-packages:${PYTHONPATH:-}

OUTDIR=${OUTDIR:-./out-qwen-sparse-attn}
mkdir -p "$OUTDIR"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$OUTDIR/$STAMP.log
JSONL=$OUTDIR/$STAMP.jsonl
: > "$JSONL"

record() { # record <suite> <case> <rc>
  printf '{"project":"qwen-sparse-attn","suite":"%s","case":"%s","rc":%d,"ts":"%s"}\n' \
    "$1" "$2" "$3" "$(date -u +%FT%TZ)" >> "$JSONL"
}

run() { # run <suite> <cmd...>
  local suite=$1; shift
  echo "=== $suite ===" | tee -a "$LOG"
  "$@" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  record "$suite" "$*" "$rc"
  echo "--- $suite rc=$rc"
}

[ -x "$VENV/bin/python" ] || { echo "ERROR: venv python 不存在: $VENV/bin/python（见 README 环境节）"; exit 2; }
[ -f "$TREE/tests/test_qsa_mars.py" ] || { echo "ERROR: 源码树缺少 tests/test_qsa_mars.py: $TREE"; exit 2; }

# ① 真卡功能（11 用例 + prefill-flag-invariant / out-buffer 不变量）
run "qsa-func" "$VENV/bin/python" "$TREE/tests/test_qsa_mars.py"

# ②（可选）厂商 oracle 三方对比（ours-vs-ref / ours-vs-vendor / vendor-vs-ref）
if [ "${VENDOR_ORACLE:-1}" = "1" ] && [ -x "$VENDOR_VENV/bin/python" ]; then
  CASES=$OUTDIR/$STAMP-cases
  run "qsa-dump-cases" "$VENV/bin/python" "$TREE/tests/test_qsa_mars.py" --dump-cases "$CASES"
  run "qsa-vendor-oracle" "$VENDOR_VENV/bin/python" "$TREE/tests/run_vendor_oracle.py"
  run "qsa-compare" "$VENV/bin/python" "$TREE/tests/compare_vendor.py"
else
  echo "--- qsa-vendor-oracle SKIPPED（VENDOR_ORACLE=0 或厂商 venv 不存在）" | tee -a "$LOG"
  record "qsa-vendor-oracle" "skipped" 0
fi

# 跨进程确定性复查（run-b vs run-a 逐位确定）
run "qsa-func-repeat" "$VENV/bin/python" "$TREE/tests/test_qsa_mars.py"

# stderr 报错扫描（辅助判据）
if grep -Eq 'HCR|ATU trap|ht error|runtime error|TRAP' "$LOG"; then
  echo "WARNING: 日志检出 HCR/runtime 报错关键字，见 $LOG" | tee -a "$LOG"
fi

echo "=== summary ==="
cat "$JSONL"
echo "RUNTESTS-DONE qwen-sparse-attn"