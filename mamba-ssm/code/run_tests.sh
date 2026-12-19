#!/bin/bash
# run_tests.sh — mamba-ssm 算子测试复现脚本（mars-hpcc-ops，风格对齐 torch/code/run_all.sh）
#
# 两段式：
#   [1] pytest tests/ops/test_selective_scan.py::test_selective_scan   期望 12/12
#   [2] python mars_verify.py（仓库根专项验证脚本）                     期望 102/102
# 可选参考面（RUN_REFERENCE=1）：triton 套件 + test_generation + mamba_inner_fn。
#
# 环境变量（按需覆盖；脚本与日志中不落 IP/凭据/内网路径）：
#   REPO_DIR            mamba-ssm-mars 源码仓根目录（含 tests/ 与 mars_verify.py） [必填]
#   VENV                安装了 mamba_ssm 的 Python 环境（venv-mamba）             [必填*]
#   PYTHON              直接指定 python 解释器（优先于 VENV 推导）                [可选]
#   HPCC_PATH           Mars HTHPCC SDK 根目录                                   [默认 /opt/hpcc]
#   CUDA_VISIBLE_DEVICES 使用的 GPU 编号                                         [默认 0]
#   RUN_REFERENCE       =1 时加跑参考面套件（triton/generation/inner_fn）        [默认 0]
#   OUTDIR              结果输出目录                                             [默认 <repo>/results/<日期>]
# * VENV/PYTHON 至少其一可用。
set -u
set -o pipefail

: "${REPO_DIR:?set REPO_DIR to the mamba-ssm-mars source checkout (contains tests/ and mars_verify.py)}"
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export PATH="$HPCC_PATH/bin:$HPCC_PATH/htgpu_llvm/bin:$PATH"
export LD_LIBRARY_PATH="$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64:${LD_LIBRARY_PATH:-}"
: "${CUDA_VISIBLE_DEVICES:=0}"; export CUDA_VISIBLE_DEVICES
: "${RUN_REFERENCE:=0}"

if [ -n "${PYTHON:-}" ]; then PY="$PYTHON"
elif [ -n "${VENV:-}" ] && [ -x "${VENV}/bin/python" ]; then PY="${VENV}/bin/python"
else PY="$(command -v python3)"; fi

HERE="$(cd "$(dirname "$0")" && pwd)"
DATE="$(date +%F)"
OUTDIR="${OUTDIR:-$HERE/../results/$DATE}"
LOGDIR="$HERE/../logs/$DATE"
mkdir -p "$OUTDIR" "$LOGDIR"
JSONL="$OUTDIR/mamba-ssm.jsonl"
: > "$JSONL"

# 测试须在不会遮蔽已安装包的工作目录运行
WORKDIR="$(mktemp -d)"; trap 'rm -rf "$WORKDIR"' EXIT

echo "=== mamba-ssm [1/2] selective_scan $(date '+%F %T') gpu=$CUDA_VISIBLE_DEVICES ===" | tee "$LOGDIR/pytest-selective_scan-$DATE.log"
( cd "$WORKDIR" && "$PY" -m pytest "$REPO_DIR/tests/ops/test_selective_scan.py::test_selective_scan" -q \
    --junitxml="$OUTDIR/junit-selective_scan.xml" ) 2>&1 | tee -a "$LOGDIR/pytest-selective_scan-$DATE.log"
rc1=${PIPESTATUS[0]}

echo "=== mamba-ssm [2/2] mars_verify ===" | tee "$LOGDIR/mars_verify-$DATE.log"
( cd "$WORKDIR" && "$PY" "$REPO_DIR/mars_verify.py" ) 2>&1 | tee -a "$LOGDIR/mars_verify-$DATE.log"
rc2=${PIPESTATUS[0]}

if [ "$RUN_REFERENCE" = "1" ]; then
  echo "=== mamba-ssm [ref] triton + generation + inner_fn ===" | tee "$LOGDIR/pytest-reference-$DATE.log"
  ( cd "$WORKDIR" && "$PY" -m pytest \
      "$REPO_DIR/tests/ops/triton/test_layernorm_gated.py" \
      "$REPO_DIR/tests/ops/triton/test_selective_state_update.py" \
      "$REPO_DIR/tests/ops/triton/test_ssd.py" \
      "$REPO_DIR/tests/test_generation.py" \
      "$REPO_DIR/tests/ops/test_selective_scan.py::test_mamba_inner_fn" \
      -q --junitxml="$OUTDIR/junit-reference.xml" ) 2>&1 | tee -a "$LOGDIR/pytest-reference-$DATE.log"
  rc3=${PIPESTATUS[0]}
fi

# junit XML → JSONL（逐用例一行，无额外依赖）
for x in "$OUTDIR"/junit*.xml; do
  [ -f "$x" ] || continue
  "$PY" - "$x" "$JSONL" <<'PYEOF'
import sys, json, xml.etree.ElementTree as ET
src, dst = sys.argv[1], sys.argv[2]
n = 0
with open(dst, "a") as f:
    for tc in ET.parse(src).iter("testcase"):
        name = "%s.%s" % (tc.get("classname", ""), tc.get("name", ""))
        st, msg = "pass", ""
        for tag, label in (("failure", "fail"), ("error", "error"), ("skipped", "skip")):
            el = tc.find(tag)
            if el is not None:
                st, msg = label, (el.get("message") or "")[:300]
                break
        f.write(json.dumps({"case": name, "status": st, "msg": msg}, ensure_ascii=False) + "\n")
        n += 1
print("JSONL appended: %d cases from %s" % (n, src))
PYEOF
done

echo "=== summary ==="
echo "[1] selective_scan rc=$rc1   expected (historical): 12/12 passed" | tee -a "$LOGDIR/summary-$DATE.log"
echo "[2] mars_verify  rc=$rc2   expected (historical): 102/102 checks passed" | tee -a "$LOGDIR/summary-$DATE.log"
[ "$RUN_REFERENCE" = "1" ] && echo "[ref] triton 580p/24s + ssd 23p/1f + generation 2/2 + inner_fn 8 marginal (known)" | tee -a "$LOGDIR/summary-$DATE.log"
echo "RUNTESTS-DONE mamba-ssm rc=$((rc1 + rc2))"
exit $((rc1 + rc2))
