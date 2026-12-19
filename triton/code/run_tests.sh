#!/bin/bash
# run_tests.sh — triton-mars mars 后端 kernel 面复现（Mars HTHPCC 真卡）
# 内容：① import/版本探针 ② kernel rel diff 套件（KERNEL_SUITE 清单，逐脚本 JSONL 记录）
# 用法：bash run_tests.sh
# 可覆盖环境变量（不含 IP/凭据/内网绝对路径）：
#   VENV        测试 venv（默认 $HOME/triton39-venv）
#   HPCC_PATH   Mars SDK 根（默认 /opt/hpcc）
#   KERNEL_SUITE kernel 验证脚本清单文件（每行一个 .py 路径；缺省则跳过该层）
#   OUTDIR      结果/日志输出目录（默认 ./out-triton）
set -u

VENV=${VENV:-$HOME/triton39-venv}
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export PATH=$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:${LD_LIBRARY_PATH:-}

OUTDIR=${OUTDIR:-./out-triton}
mkdir -p "$OUTDIR"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$OUTDIR/$STAMP.log
JSONL=$OUTDIR/$STAMP.jsonl
: > "$JSONL"

record() { # record <suite> <case> <rc>
  printf '{"project":"triton","suite":"%s","case":"%s","rc":%d,"ts":"%s"}\n' \
    "$1" "$2" "$3" "$(date -u +%FT%TZ)" >> "$JSONL"
}

[ -x "$VENV/bin/python" ] || { echo "ERROR: venv python 不存在: $VENV/bin/python"; exit 2; }
PY=$VENV/bin/python

# ---------- ① import / 版本探针 ----------
echo "=== triton-import-probe ===" | tee -a "$LOG"
"$PY" -c 'import triton; print(triton.__version__)' 2>&1 | tee -a "$LOG"
record "import-probe" "version" "${PIPESTATUS[0]}"

# ---------- ② kernel rel diff 套件 ----------
if [ -n "${KERNEL_SUITE:-}" ] && [ -f "${KERNEL_SUITE}" ]; then
  while IFS= read -r s; do
    case "$s" in ''|\#*) continue ;; esac
    [ -f "$s" ] || { echo "skip missing: $s" | tee -a "$LOG"; continue; }
    echo "=== kernel:$(basename "$s") ===" | tee -a "$LOG"
    "$PY" "$s" 2>&1 | tee -a "$LOG"
    record "kernel-rel-diff" "$(basename "$s")" "${PIPESTATUS[0]}"
  done < "$KERNEL_SUITE"
else
  echo "KERNEL_SUITE 未设置/不存在；跳过 kernel rel diff 层（历史期望值见 README）" | tee -a "$LOG"
fi

echo "=== summary ==="
cat "$JSONL"
echo "RUNTESTS-DONE triton"
