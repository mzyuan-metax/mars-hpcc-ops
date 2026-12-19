#!/bin/bash
# run_tests.sh — tvm-mars hpcc 后端 suite 复现（Mars HTHPCC 真卡）
# 内容：① 设备探针 ② backend suite（AGENTS.md 验证口径五组 pytest）
# 用法：bash run_tests.sh
# 可覆盖环境变量（不含 IP/凭据/内网绝对路径）：
#   VENV      测试 venv（默认 $HOME/tvm-venv）
#   TVM_SRC   tvm-mars 源码树根（tests/ 所在；默认 $HOME/tvm-mars）
#   HPCC_PATH Mars SDK 根（默认 /opt/hpcc）
#   OUTDIR    结果/日志输出目录（默认 ./out-tvm）
set -u

VENV=${VENV:-$HOME/tvm-venv}
TVM_SRC=${TVM_SRC:-$HOME/tvm-mars}
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export PATH=$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$PATH   # htcc 须在 PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:${LD_LIBRARY_PATH:-}  # libmpi 运行依赖

OUTDIR=${OUTDIR:-./out-tvm}
mkdir -p "$OUTDIR"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$OUTDIR/$STAMP.log
JSONL=$OUTDIR/$STAMP.jsonl
: > "$JSONL"

record() { # record <suite> <case> <rc>
  printf '{"project":"tvm","suite":"%s","case":"%s","rc":%d,"ts":"%s"}\n' \
    "$1" "$2" "$3" "$(date -u +%FT%TZ)" >> "$JSONL"
}

[ -x "$VENV/bin/python" ] || { echo "ERROR: venv python 不存在: $VENV/bin/python"; exit 2; }
[ -d "$TVM_SRC/tests/python" ] || { echo "ERROR: 源码树缺少 tests/python: $TVM_SRC"; exit 2; }
PY=$VENV/bin/python

# ---------- ① 设备探针 ----------
echo "=== tvm-device-probe ===" | tee -a "$LOG"
"$PY" -c "import tvm; d=tvm.device('hpcc',0); print(tvm.__version__, d.exist, d.max_threads_per_block)" 2>&1 | tee -a "$LOG"
record "device-probe" "hpcc-exist" "${PIPESTATUS[0]}"

# ---------- ② backend suite ----------
echo "=== tvm-backend-suite ===" | tee -a "$LOG"
( cd "$TVM_SRC" && "$PY" -m pytest \
    tests/python/contrib/test_htcc_arch.py \
    tests/python/tirx/test_hpcc_launch.py \
    tests/python/tirx/codegen/test_codegen_hpcc.py \
    tests/python/tirx/tile/hpcc/ \
    tests/python/s_tir/test_hpcc_wmma_bf16.py -q ) 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
record "backend-suite" "hpcc-five-groups" "$rc"

# 从日志提取 pytest 汇总行落 summary
grep -E '[0-9]+ (passed|failed|xfailed|xpassed|skipped|deselected)' "$LOG" | tail -1 > "$OUTDIR/$STAMP.summary" || true
echo "=== summary ==="
cat "$JSONL"
cat "$OUTDIR/$STAMP.summary" 2>/dev/null
echo "RUNTESTS-DONE tvm"
