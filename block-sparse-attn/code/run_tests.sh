#!/bin/bash
# run_tests.sh — block-sparse-attn 算子测试复现（Mars HTHPCC 真卡）
# 内容：① block_sparse_tests/fwd/full_test.py（432 用例）
#       ② block_sparse_tests/fwdbwd/full_test.py（288 用例）
# 用法：VENV=<测试 venv> bash run_tests.sh
# 可覆盖环境变量（不含 IP/凭据/内网绝对路径）：
#   VENV    测试 venv（**必填**——本项目无专属 venv，需先建 venv 并安装
#           ~/block-sparse-attn-wheels 中的 wheel，见 README 环境节）
#   TREE    移植仓库源码树根（默认 $HOME/block-sparse-attn）
#   HPCC_PATH  Mars SDK 根（默认 /opt/hpcc）——torch hpcc 集成以此为键，必导出
#   OUTDIR  结果/日志输出目录（默认 ./out-block-sparse-attn）
set -u

TREE=${TREE:-$HOME/block-sparse-attn}
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export PATH=$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:${LD_LIBRARY_PATH:-}
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

if [ -z "${VENV:-}" ]; then
  echo "ERROR: 本项目无专属 venv；请设置 VENV=<测试 venv>（先基于 fa-venv python 建 venv、"
  echo "       离线安装 block-sparse-attn wheel；跑测试必须导出 HPCC_PATH）。"
  exit 2
fi
VENV=$VENV

OUTDIR=${OUTDIR:-./out-block-sparse-attn}
mkdir -p "$OUTDIR"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$OUTDIR/$STAMP.log
JSONL=$OUTDIR/$STAMP.jsonl
: > "$JSONL"

record() { # record <suite> <case> <rc>
  printf '{"project":"block-sparse-attn","suite":"%s","case":"%s","rc":%d,"ts":"%s"}\n' \
    "$1" "$2" "$3" "$(date -u +%FT%TZ)" >> "$JSONL"
}

run_suite() { # run_suite <suite> <test-file>
  local suite=$1 file=$2
  echo "=== $suite ===" | tee -a "$LOG"
  if "$VENV/bin/python" -c "import pytest" >/dev/null 2>&1; then
    ( cd "$TREE" && "$VENV/bin/python" -m pytest -q "$file" ) 2>&1 | tee -a "$LOG"
  else
    ( cd "$TREE" && "$VENV/bin/python" "$file" ) 2>&1 | tee -a "$LOG"
  fi
  local rc=${PIPESTATUS[0]}
  record "$suite" "$file" "$rc"
  echo "--- $suite rc=$rc"
}

[ -x "$VENV/bin/python" ] || { echo "ERROR: venv python 不存在: $VENV/bin/python"; exit 2; }
[ -f "$TREE/block_sparse_tests/fwd/full_test.py" ] || { echo "ERROR: 源码树缺少 block_sparse_tests/: $TREE"; exit 2; }
"$VENV/bin/python" -c "import block_sparse_attn" >/dev/null 2>&1 || {
  echo "ERROR: $VENV 内 block_sparse_attn 不可导入——请先安装 wheel"; exit 2; }

# ① 前向套件（期望 432 passed）
run_suite "bsa-fwd" "block_sparse_tests/fwd/full_test.py"
# ② 前向+反向套件（期望 288 passed）
run_suite "bsa-fwdbwd" "block_sparse_tests/fwdbwd/full_test.py"

# stderr 报错扫描（辅助判据）
if grep -Eq 'HCR|ATU trap|ht error|runtime error|TRAP' "$LOG"; then
  echo "WARNING: 日志检出 HCR/runtime 报错关键字，见 $LOG" | tee -a "$LOG"
fi

echo "=== summary ==="
cat "$JSONL"
echo "RUNTESTS-DONE block-sparse-attn"