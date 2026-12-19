#!/bin/bash
# run_tests.sh — tilelang-mars hpcc 后端复现（Mars HTHPCC 真卡）
# 内容：① import 冒烟 ② 配对 tileops 算子套件（binary_arith + argreduce）
# 用法：bash run_tests.sh
# 可覆盖环境变量（不含 IP/凭据/内网绝对路径）：
#   VENV        测试 venv（默认 $HOME/tl-build-venv）
#   TILEOPS_SRC tileops-mars 源码树根（配对套件所在；缺省则跳过该层）
#   HPCC_PATH   Mars SDK 根（默认 /opt/hpcc）
#   TILELANG_CACHE_DIR tilelang JIT 缓存目录（建议 per-build 隔离，缺省用默认缓存）
#   OUTDIR      结果/日志输出目录（默认 ./out-tilelang）
set -u

VENV=${VENV:-$HOME/tl-build-venv}
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export PATH=$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:${LD_LIBRARY_PATH:-}  # libmpi.so.40
[ -n "${TILELANG_CACHE_DIR:-}" ] && export TILELANG_CACHE_DIR

OUTDIR=${OUTDIR:-./out-tilelang}
mkdir -p "$OUTDIR"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$OUTDIR/$STAMP.log
JSONL=$OUTDIR/$STAMP.jsonl
: > "$JSONL"

record() { # record <suite> <case> <rc>
  printf '{"project":"tilelang","suite":"%s","case":"%s","rc":%d,"ts":"%s"}\n' \
    "$1" "$2" "$3" "$(date -u +%FT%TZ)" >> "$JSONL"
}

[ -x "$VENV/bin/python" ] || { echo "ERROR: venv python 不存在: $VENV/bin/python"; exit 2; }
PY=$VENV/bin/python

# ---------- ① import 冒烟 ----------
echo "=== tilelang-import-smoke ===" | tee -a "$LOG"
"$PY" -c "import tilelang; import tilelang.hpcc; print(tilelang.__version__)" 2>&1 | tee -a "$LOG"
record "import-smoke" "tilelang.hpcc" "${PIPESTATUS[0]}"

# ---------- ② 配对 tileops 算子套件 ----------
if [ -n "${TILEOPS_SRC:-}" ] && [ -d "$TILEOPS_SRC/tests/ops" ]; then
  echo "=== tilelang-op-suite (via tileops) ===" | tee -a "$LOG"
  ( cd "$TILEOPS_SRC" && "$PY" -m pytest \
      tests/ops/test_binary_arith.py tests/ops/test_argreduce.py -q ) 2>&1 | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  record "op-suite" "binary-arith+argreduce" "$rc"
  grep -E '[0-9]+ (passed|failed|xfailed|xpassed|skipped)' "$LOG" | tail -1 > "$OUTDIR/$STAMP.summary" || true
else
  echo "TILEOPS_SRC 未设置/不含 tests/ops；跳过算子套件层（历史期望：271 passed / 1 xfailed / 1 xpassed）" | tee -a "$LOG"
fi

echo "=== summary ==="
cat "$JSONL"
cat "$OUTDIR/$STAMP.summary" 2>/dev/null
echo "RUNTESTS-DONE tilelang"
