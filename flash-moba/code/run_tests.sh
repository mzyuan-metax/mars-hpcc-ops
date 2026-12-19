#!/bin/bash
# run_tests.sh — flash-moba 算子测试复现（Mars HTHPCC 真卡）
# 内容：① test_moba_attn.py（attention fwd+bwd，上游断言门禁）
#       ② test_fused_topk.py（fused block top-k 精确比对）
#       ③ test_triton_mean_pool.py（fp16 判过；bf16 预期 FAIL=工具链缺口）
# 用法：bash run_tests.sh
# 可覆盖环境变量（不含 IP/凭据/内网绝对路径）：
#   VENV    测试 venv（默认 $HOME/venv-moba；需 pytest + triton + einops）
#   TREE    移植仓库源码树根（默认 $HOME/flash-moba）
#   HPCC_PATH  Mars SDK 根（默认 /opt/hpcc）——torch hpcc 集成以此为键，必导出
#   OUTDIR  结果/日志输出目录（默认 ./out-flash-moba）
#   BASE_SITE_PACKAGES  hpcc-torch venv 的 site-packages（可选，追加进 PYTHONPATH）
set -u

VENV=${VENV:-$HOME/venv-moba}
TREE=${TREE:-$HOME/flash-moba}
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export PATH=$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64:${LD_LIBRARY_PATH:-}
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
if [ -n "${BASE_SITE_PACKAGES:-}" ]; then
  export PYTHONPATH=$BASE_SITE_PACKAGES:${PYTHONPATH:-}
fi

OUTDIR=${OUTDIR:-./out-flash-moba}
mkdir -p "$OUTDIR"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$OUTDIR/$STAMP.log
JSONL=$OUTDIR/$STAMP.jsonl
: > "$JSONL"

record() { # record <suite> <case> <rc>
  printf '{"project":"flash-moba","suite":"%s","case":"%s","rc":%d,"ts":"%s"}\n' \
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
"$VENV/bin/python" -c "import pytest" >/dev/null 2>&1 || { echo "ERROR: $VENV 内无 pytest"; exit 2; }
[ -f "$TREE/tests/test_moba_attn.py" ] || { echo "ERROR: 源码树缺少 tests/: $TREE"; exit 2; }

# ① MoBA attention fwd+bwd（受控网格；上游断言门禁 fwd ≤2×、dq/dk/dv ≤3×）
run "moba-attn" "$VENV/bin/python" -m pytest -q "$TREE/tests/test_moba_attn.py"

# ② fused topk（精确值/索引比对）
run "fused-topk" "$VENV/bin/python" -m pytest -q "$TREE/tests/test_fused_topk.py"

# ③ triton mean-pool（fp16 判过；bf16 用例预期 FAIL=hcTriton codegen 缺口，非移植问题）
run "triton-mean-pool" "$VENV/bin/python" -m pytest -q "$TREE/tests/test_triton_mean_pool.py"

# stderr 报错扫描（辅助判据；mean-pool bf16 的编译失败信息属预期）
if grep -Eq 'HCR|ATU trap|ht error|runtime error|TRAP' "$LOG"; then
  echo "WARNING: 日志检出 HCR/runtime 报错关键字（注意区分 mean-pool bf16 预期失败），见 $LOG" | tee -a "$LOG"
fi

echo "=== summary ==="
cat "$JSONL"
echo "RUNTESTS-DONE flash-moba"