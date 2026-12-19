#!/bin/bash
# run_tests.sh — flash-attn-3 算子测试复现（Mars HTHPCC 真卡）
# 内容：① tests/fa3_e2e.py（32 项 e2e，vs fp32 精确参考）
#       ② tests/fa3_error_parity.py（报错契约捕获）
# 用法：bash run_tests.sh
# 可覆盖环境变量（不含 IP/凭据/内网绝对路径）：
#   VENV    测试 venv（默认 $HOME/venv-fa3-port）
#   TREE    移植仓库源码树根（默认 $HOME/flash-attn3-mars）
#   HPCC_PATH  Mars SDK 根（默认 /opt/hpcc）
#   OUTDIR  结果/日志输出目录（默认 ./out-flash-attn-3）
#   VENDOR_COMPARE=1 时另跑厂商参照 venv（VENDOR_VENV，默认 $HOME/venv-fa3-vendor，
#   若存在）做 --compare 直接输出对比
set -u

VENV=${VENV:-$HOME/venv-fa3-port}
TREE=${TREE:-$HOME/flash-attn3-mars}
VENDOR_VENV=${VENDOR_VENV:-$HOME/venv-fa3-vendor}
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export PATH=$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64:${LD_LIBRARY_PATH:-}
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

OUTDIR=${OUTDIR:-./out-flash-attn-3}
mkdir -p "$OUTDIR"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$OUTDIR/$STAMP.log
JSONL=$OUTDIR/$STAMP.jsonl
: > "$JSONL"

record() { # record <suite> <case> <rc>
  printf '{"project":"flash-attn-3","suite":"%s","case":"%s","rc":%d,"ts":"%s"}\n' \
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
[ -f "$TREE/tests/fa3_e2e.py" ] || { echo "ERROR: 源码树缺少 tests/fa3_e2e.py: $TREE"; exit 2; }

# ① e2e 矩阵（vs fp32 精确参考；32 项）
run "fa3-e2e" "$VENV/bin/python" "$TREE/tests/fa3_e2e.py"

# ② 报错契约
if [ -f "$TREE/tests/fa3_error_parity.py" ]; then
  run "fa3-error-parity" "$VENV/bin/python" "$TREE/tests/fa3_error_parity.py"
fi

# ③（可选）厂商参照对比
if [ "${VENDOR_COMPARE:-0}" = "1" ] && [ -x "$VENDOR_VENV/bin/python" ]; then
  DUMP=$OUTDIR/$STAMP-ours.dump
  run "fa3-e2e-dump" "$VENV/bin/python" "$TREE/tests/fa3_e2e.py" --dump "$DUMP"
  run "fa3-e2e-compare" "$VENDOR_VENV/bin/python" "$TREE/tests/fa3_e2e.py" --compare "$DUMP"
fi

echo "=== summary ==="
cat "$JSONL"
echo "RUNTESTS-DONE flash-attn-3"