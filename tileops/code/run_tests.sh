#!/bin/bash
# run_tests.sh — tileops-mars 算子套件复现（Mars HTHPCC 真卡）
# 内容：tileops 树内 pytest tests/ops/test_binary_arith.py + test_argreduce.py
#       （历史期望：271 passed / 1 xfailed / 1 xpassed）
# 用法：bash run_tests.sh
# 可覆盖环境变量（不含 IP/凭据/内网绝对路径）：
#   VENV      测试 venv（默认 $HOME/tileops-venv）
#   TILEOPS_SRC  tileops-mars 源码树根（默认 $HOME/TileOPs）
#   HPCC_PATH Mars SDK 根（默认 /opt/hpcc）
#   TILELANG_CACHE_DIR tilelang JIT 缓存目录（建议 per-build 隔离）
#   OUTDIR    结果/日志输出目录（默认 ./out-tileops）
set -u

VENV=${VENV:-$HOME/tileops-venv}
TILEOPS_SRC=${TILEOPS_SRC:-$HOME/TileOPs}
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export PATH=$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:${LD_LIBRARY_PATH:-}  # libmpi.so.40
[ -n "${TILELANG_CACHE_DIR:-}" ] && export TILELANG_CACHE_DIR

OUTDIR=${OUTDIR:-./out-tileops}
mkdir -p "$OUTDIR"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$OUTDIR/$STAMP.log
JSONL=$OUTDIR/$STAMP.jsonl
: > "$JSONL"

record() { # record <suite> <case> <rc>
  printf '{"project":"tileops","suite":"%s","case":"%s","rc":%d,"ts":"%s"}\n' \
    "$1" "$2" "$3" "$(date -u +%FT%TZ)" >> "$JSONL"
}

[ -x "$VENV/bin/python" ] || { echo "ERROR: venv python 不存在: $VENV/bin/python"; exit 2; }
[ -f "$TILEOPS_SRC/tests/ops/test_binary_arith.py" ] || { echo "ERROR: 源码树缺少 tests/ops: $TILEOPS_SRC"; exit 2; }

echo "=== tileops-op-suite ===" | tee -a "$LOG"
( cd "$TILEOPS_SRC" && "$VENV/bin/python" -m pytest \
    tests/ops/test_binary_arith.py tests/ops/test_argreduce.py -q ) 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
record "op-suite" "binary-arith+argreduce" "$rc"

grep -E '[0-9]+ (passed|failed|xfailed|xpassed|skipped)' "$LOG" | tail -1 > "$OUTDIR/$STAMP.summary" || true
echo "=== summary ==="
cat "$JSONL"
cat "$OUTDIR/$STAMP.summary" 2>/dev/null
echo "RUNTESTS-DONE tileops"
