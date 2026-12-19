#!/bin/bash
# run_tests.sh — flash-mla 算子测试复现（Mars HTHPCC 真卡）
# 内容：tests/test_flash_mla.py（flash_mla vs 参考 SDPA，bf16+fp16 多 shape）
# 用法：VENV=<测试 venv> bash run_tests.sh
# 可覆盖环境变量（不含 IP/凭据/内网绝对路径）：
#   VENV    测试 venv（**必填**——本项目无专属 venv，需先建 venv 并安装
#           ~/flash-mla-wheels 中的 wheel，见 README 环境节）
#   TREE    移植仓库源码树根（默认 $HOME/FlashMLA）
#   HPCC_PATH  Mars SDK 根（默认 /opt/hpcc）
#   OUTDIR  结果/日志输出目录（默认 ./out-flash-mla）
set -u

TREE=${TREE:-$HOME/FlashMLA}
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export PATH=$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64:${LD_LIBRARY_PATH:-}
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

if [ -z "${VENV:-}" ]; then
  echo "ERROR: 本项目无专属 venv；请设置 VENV=<测试 venv>（先基于 fa-venv python 建 venv、"
  echo "       .pth 桥接 torch/hcTriton site-packages，再离线安装 flash-mla wheel）。"
  exit 2
fi
VENV=$VENV

OUTDIR=${OUTDIR:-./out-flash-mla}
mkdir -p "$OUTDIR"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$OUTDIR/$STAMP.log
JSONL=$OUTDIR/$STAMP.jsonl
: > "$JSONL"

record() { # record <suite> <case> <rc>
  printf '{"project":"flash-mla","suite":"%s","case":"%s","rc":%d,"ts":"%s"}\n' \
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

[ -x "$VENV/bin/python" ] || { echo "ERROR: venv python 不存在: $VENV/bin/python"; exit 2; }
[ -f "$TREE/tests/test_flash_mla.py" ] || { echo "ERROR: 源码树缺少 tests/test_flash_mla.py: $TREE"; exit 2; }
"$VENV/bin/python" -c "import flash_mla" >/dev/null 2>&1 || {
  echo "ERROR: $VENV 内 flash_mla 不可导入——请先安装 flash-mla-wheels 中的 wheel"; exit 2; }

# MLA 真卡功能测试（vs 参考 SDPA；bf16+fp16 多 shape，causal/varlen，block 1/16/64）
run "mla-func" "$VENV/bin/python" "$TREE/tests/test_flash_mla.py"

# stderr 报错扫描（辅助判据）
if grep -Eq 'HCR|ATU trap|ht error|runtime error|TRAP' "$LOG"; then
  echo "WARNING: 日志检出 HCR/runtime 报错关键字，见 $LOG" | tee -a "$LOG"
fi

echo "=== summary ==="
cat "$JSONL"
echo "RUNTESTS-DONE flash-mla"