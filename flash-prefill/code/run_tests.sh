#!/bin/bash
# run_tests.sh — flash-prefill 算子测试复现（Mars HTHPCC 真卡）
# 内容：tests/test_flash_prefill_mars.py（dense 参考还原判据，7 用例）
# 用法：bash run_tests.sh
# 可覆盖环境变量（不含 IP/凭据/内网绝对路径）：
#   VENV    测试 venv（默认 $HOME/venv-prefill）
#   TREE    移植仓库源码树根（默认 $HOME/flash-prefill-mars）
#   HPCC_PATH  Mars SDK 根（默认 /opt/hpcc）
#   OUTDIR  结果/日志输出目录（默认 ./out-flash-prefill）
#   BASE_VENV  torch/hcTriton 基座 venv（默认 $HOME/fa-venv；其 site-packages 经
#             PYTHONPATH 注入——venv --system-site-packages 不含它）
set -u

VENV=${VENV:-$HOME/venv-prefill}
TREE=${TREE:-$HOME/flash-prefill-mars}
BASE_VENV=${BASE_VENV:-$HOME/fa-venv}
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export PATH=$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64:${LD_LIBRARY_PATH:-}
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTHONPATH=$BASE_VENV/lib/python3.12/site-packages:${PYTHONPATH:-}

OUTDIR=${OUTDIR:-./out-flash-prefill}
mkdir -p "$OUTDIR"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$OUTDIR/$STAMP.log
JSONL=$OUTDIR/$STAMP.jsonl
: > "$JSONL"

record() { # record <suite> <case> <rc>
  printf '{"project":"flash-prefill","suite":"%s","case":"%s","rc":%d,"ts":"%s"}\n' \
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
[ -f "$TREE/tests/test_flash_prefill_mars.py" ] || { echo "ERROR: 源码树缺少 tests/test_flash_prefill_mars.py: $TREE"; exit 2; }

# 功能测试（dense causal fp32 参考 + 阈值放宽全选还原判据；7 用例）
run "prefill-func" "$VENV/bin/python" "$TREE/tests/test_flash_prefill_mars.py"

# stderr 报错扫描（辅助判据；private memory 告警 → 疑 autotune 大 tile 配置）
if grep -Eq 'HCR|ATU trap|ht error|runtime error|TRAP|private memory' "$LOG"; then
  echo "WARNING: 日志检出 HCR/runtime/private memory 关键字，见 $LOG" | tee -a "$LOG"
fi

echo "=== summary ==="
cat "$JSONL"
echo "RUNTESTS-DONE flash-prefill"