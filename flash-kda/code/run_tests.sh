#!/bin/bash
# run_tests.sh — flash-kda 算子测试复现（Mars HTHPCC 真卡）
# 内容：tests/test_fwd_mars.py（KDA fwd 真卡功能，vs torch 参考 + 可选厂商 oracle）
# 用法：bash run_tests.sh
# 可覆盖环境变量（不含 IP/凭据/内网绝对路径）：
#   VENV    测试 venv（默认 $HOME/venv-kda-ours）
#   TREE    移植仓库源码树根（默认 $HOME/flash-kda-mars）
#   HPCC_PATH  Mars SDK 根（默认 /opt/hpcc）
#   OUTDIR  结果/日志输出目录（默认 ./out-flash-kda）
#   KDA_VENDOR_SO  厂商原生 .so 路径（可选；设置后测试脚本加跑厂商 oracle 对照）
set -u

VENV=${VENV:-$HOME/venv-kda-ours}
TREE=${TREE:-$HOME/flash-kda-mars}
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export PATH=$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64:${LD_LIBRARY_PATH:-}
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
[ -n "${KDA_VENDOR_SO:-}" ] && export KDA_VENDOR_SO

OUTDIR=${OUTDIR:-./out-flash-kda}
mkdir -p "$OUTDIR"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$OUTDIR/$STAMP.log
JSONL=$OUTDIR/$STAMP.jsonl
: > "$JSONL"

record() { # record <suite> <case> <rc>
  printf '{"project":"flash-kda","suite":"%s","case":"%s","rc":%d,"ts":"%s"}\n' \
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
[ -f "$TREE/tests/test_fwd_mars.py" ] || { echo "ERROR: 源码树缺少 tests/test_fwd_mars.py: $TREE"; exit 2; }

# KDA 真卡功能测试（5 用例 + softplus 回退冒烟；判据见 process/method.md）
run "kda-fwd" "$VENV/bin/python" "$TREE/tests/test_fwd_mars.py"

# stderr 报错扫描（辅助判据）
if grep -Eq 'HCR|ATU trap|ht error|runtime error|TRAP' "$LOG"; then
  echo "WARNING: 日志检出 HCR/runtime 报错关键字，见 $LOG" | tee -a "$LOG"
fi

echo "=== summary ==="
cat "$JSONL"
echo "RUNTESTS-DONE flash-kda"