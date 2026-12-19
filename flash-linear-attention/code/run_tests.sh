#!/bin/bash
# run_tests.sh — flash-linear-attention 算子测试复现（Mars HTHPCC 真卡）
# 内容：① oracle_dump（ours 全 suite dump）② GDN 梯度检查 ③ bf16 广谱探针
#       ④ 上游 pytest 子集（pytest 可用时）⑤（可选）厂商 oracle 对比
# 用法：bash run_tests.sh
# 可覆盖环境变量（不含 IP/凭据/内网绝对路径）：
#   VENV    测试 venv（默认 $HOME/venv-fla）
#   TREE    移植仓库源码树根（默认 $HOME/flash-linear-attention-mars）
#   HPCC_PATH  Mars SDK 根（默认 /opt/hpcc）
#   OUTDIR  结果/日志输出目录（默认 ./out-flash-linear-attention）
#   VENDOR_VENV  厂商参照 venv（默认 $HOME/venv-fla-vendor；存在且 VENDOR_COMPARE=1 时跑对比）
#   RUN_MODEL_E2E=1 时加跑模型级 E2E（~3min）
set -u

VENV=${VENV:-$HOME/venv-fla}
TREE=${TREE:-$HOME/flash-linear-attention-mars}
VENDOR_VENV=${VENDOR_VENV:-$HOME/venv-fla-vendor}
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export PATH=$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64:${LD_LIBRARY_PATH:-}
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

OUTDIR=${OUTDIR:-./out-flash-linear-attention}
mkdir -p "$OUTDIR"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$OUTDIR/$STAMP.log
JSONL=$OUTDIR/$STAMP.jsonl
: > "$JSONL"

record() { # record <suite> <case> <rc>
  printf '{"project":"flash-linear-attention","suite":"%s","case":"%s","rc":%d,"ts":"%s"}\n' \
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
[ -d "$TREE/tests/mars" ] || { echo "ERROR: 源码树缺少 tests/mars/: $TREE"; exit 2; }

# ① ours 全 suite dump（oracle 对比输入；固定种子可复现）
DUMP=$OUTDIR/$STAMP-ours.pt
run "oracle-dump" "$VENV/bin/python" "$TREE/tests/mars/oracle_dump.py" --suite all --out "$DUMP"

# ② GDN 梯度检查（bf16/fp16 vs 同种子 fp32 前向+反向）
run "grad-check-gdn" "$VENV/bin/python" "$TREE/tests/mars/grad_check_gdn.py" bf16 fp16

# ③ bf16 前向+反向广谱探针（缺口扫描；chunk_kda 反向预期 FAIL=工具链缺口）
run "probe-bwd-sweep" "$VENV/bin/python" "$TREE/tests/mars/probe_bwd_sweep.py"

# ④ 上游 pytest 子集（pytest 不可用则跳过并记录）
if "$VENV/bin/python" -c "import pytest" >/dev/null 2>&1; then
  run "pytest-ops-subset" "$VENV/bin/python" -m pytest -q \
    "$TREE/tests/ops/test_gated_delta.py" "$TREE/tests/ops/test_solve_tril.py" "$TREE/tests/ops/test_utils.py"
else
  echo "--- pytest-ops-subset SKIPPED (pytest not in venv)" | tee -a "$LOG"
  record "pytest-ops-subset" "skipped-no-pytest" 0
fi

# ⑤（可选）厂商 oracle 对比
if [ "${VENDOR_COMPARE:-1}" = "1" ] && [ -x "$VENDOR_VENV/bin/python" ]; then
  VDUMP=$OUTDIR/$STAMP-vendor.pt
  run "oracle-dump-vendor" "$VENDOR_VENV/bin/python" "$TREE/tests/mars/oracle_dump.py" --suite all --out "$VDUMP"
  run "oracle-compare" "$VENV/bin/python" "$TREE/tests/mars/oracle_compare.py" "$DUMP" "$VDUMP"
fi

# ⑥（可选）模型级 E2E
if [ "${RUN_MODEL_E2E:-0}" = "1" ]; then
  run "model-e2e-gdn" "$VENV/bin/python" -m pytest -q "$TREE/tests/models/test_modeling_gated_deltanet.py"
fi

# stderr 报错扫描（辅助判据）
if grep -Eq 'HCR|ATU trap|ht error|runtime error|TRAP' "$LOG"; then
  echo "WARNING: 日志检出 HCR/runtime 报错关键字，见 $LOG" | tee -a "$LOG"
fi

echo "=== summary ==="
cat "$JSONL"
echo "RUNTESTS-DONE flash-linear-attention"