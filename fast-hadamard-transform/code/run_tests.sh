#!/bin/bash
# run_tests.sh — fast-hadamard-transform 算子测试复现脚本（mars-hpcc-ops，风格对齐 torch/code/run_all.sh）
#
# 在目标环境运行已安装的 fast_hadamard_transform CUDA 扩展的上游测试套件。
# 测试文件来自 fast-hadamard-transform-mars 源码仓（tests/）。
# 注意：scipy 仅为测试参考依赖（kernel 本身不需要），测试环境需预装。
#
# 环境变量（按需覆盖；脚本与日志中不落 IP/凭据/内网路径）：
#   REPO_DIR            fast-hadamard-transform-mars 源码仓根目录（含 tests/） [必填]
#   VENV                安装了 fast_hadamard_transform 的 Python 环境目录      [可选]
#   PYTHON              直接指定 python 解释器（优先于 VENV 推导）             [可选]
#   HPCC_PATH           Mars HTHPCC SDK 根目录                                [默认 /opt/hpcc]
#   CUDA_VISIBLE_DEVICES 使用的 GPU 编号                                      [默认 0]
#   OUTDIR              结果输出目录                                          [默认 <repo>/results/<日期>]
set -u
set -o pipefail

: "${REPO_DIR:?set REPO_DIR to the fast-hadamard-transform-mars source checkout (contains tests/)}"
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export PATH="$HPCC_PATH/bin:$HPCC_PATH/htgpu_llvm/bin:$PATH"
export LD_LIBRARY_PATH="$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64:${LD_LIBRARY_PATH:-}"
: "${CUDA_VISIBLE_DEVICES:=0}"; export CUDA_VISIBLE_DEVICES

if [ -n "${PYTHON:-}" ]; then PY="$PYTHON"
elif [ -n "${VENV:-}" ] && [ -x "${VENV}/bin/python" ]; then PY="${VENV}/bin/python"
else PY="$(command -v python3)"; fi

if ! "$PY" -c "import scipy" 2>/dev/null; then
  echo "WARNING: scipy not found — test reference will fail (pip install scipy first)" | tee /dev/stderr
fi

HERE="$(cd "$(dirname "$0")" && pwd)"
DATE="$(date +%F)"
OUTDIR="${OUTDIR:-$HERE/../results/$DATE}"
LOGDIR="$HERE/../logs/$DATE"
mkdir -p "$OUTDIR" "$LOGDIR"
LOG="$LOGDIR/pytest-$DATE.log"
JSONL="$OUTDIR/fast-hadamard-transform.jsonl"

echo "=== fast-hadamard-transform op tests $(date '+%F %T') gpu=$CUDA_VISIBLE_DEVICES ===" | tee "$LOG"
"$PY" -m pytest "$REPO_DIR/tests" -q \
  --junitxml="$OUTDIR/junit.xml" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}

# junit XML → JSONL（逐用例一行，无额外依赖）
"$PY" - "$OUTDIR/junit.xml" "$JSONL" <<'PYEOF'
import sys, json, xml.etree.ElementTree as ET
src, dst = sys.argv[1], sys.argv[2]
n = 0
with open(dst, "w") as f:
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
print("JSONL: %d cases -> %s" % (n, dst))
PYEOF

echo "=== summary ===" | tee -a "$LOG"
grep -E "passed|failed|error" "$LOG" | tail -3 | tee -a "$LOG"
echo "expected (historical, AGENTS.md): 51 passed"
echo "RUNTESTS-DONE fast-hadamard-transform rc=$rc"
exit "$rc"
