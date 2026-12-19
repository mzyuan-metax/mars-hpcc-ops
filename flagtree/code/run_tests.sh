#!/bin/bash
# run_tests.sh — flagtree 测试复现脚本（mars-hpcc-ops，风格对齐 torch/code/run_all.sh）
#
# 两段式：
#   [1] import 级自检：triton 后端发现 / mars 插件 / HpccDriver / target 断言
#   [2] kernel 级验证：flagtree_verify.py（仓库外验证脚本）期望 SUMMARY 8/8 PASS
#
# 环境变量（按需覆盖；脚本与日志中不落 IP/凭据/内网路径）：
#   REPO_DIR            flagtree-mars 源码仓根目录                        [必填]
#   VERIFY_SCRIPT       flagtree_verify.py 验证脚本路径（仓库外）          [必填]
#   VENV                隔离测试 venv（venv-flagtree，--system-site-packages）[必填*]
#   PYTHON              直接指定 python 解释器（优先于 VENV 推导）          [可选]
#   HPCC_PATH           Mars HTHPCC SDK 根目录                            [默认 /opt/hpcc]
#   CUDA_VISIBLE_DEVICES 使用的 GPU 编号                                  [默认 0]
#   OUTDIR              结果输出目录                                      [默认 <repo>/results/<日期>]
# * VENV/PYTHON 至少其一可用。
set -u
set -o pipefail

: "${REPO_DIR:?set REPO_DIR to the flagtree-mars source checkout}"
: "${VERIFY_SCRIPT:?set VERIFY_SCRIPT to the flagtree_verify.py path (out-of-repo verify script)}"
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export PATH="$HPCC_PATH/bin:$HPCC_PATH/htgpu_llvm/bin:$PATH"
export LD_LIBRARY_PATH="$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:${LD_LIBRARY_PATH:-}"
: "${CUDA_VISIBLE_DEVICES:=0}"; export CUDA_VISIBLE_DEVICES
# 源码树形态：后端从 in-tree 发现（wheel 安装形态可置 TRITON_BACKENDS_IN_TREE=0）
: "${TRITON_BACKENDS_IN_TREE:=1}"; export TRITON_BACKENDS_IN_TREE

if [ -n "${PYTHON:-}" ]; then PY="$PYTHON"
elif [ -n "${VENV:-}" ] && [ -x "${VENV}/bin/python" ]; then PY="${VENV}/bin/python"
else PY="$(command -v python3)"; fi

HERE="$(cd "$(dirname "$0")" && pwd)"
DATE="$(date +%F)"
OUTDIR="${OUTDIR:-$HERE/../results/$DATE}"
LOGDIR="$HERE/../logs/$DATE"
mkdir -p "$OUTDIR" "$LOGDIR"
JSONL="$OUTDIR/flagtree.jsonl"

WORKDIR="$(mktemp -d)"; trap 'rm -rf "$WORKDIR"' EXIT

echo "=== flagtree [1] import-level selfcheck $(date '+%F %T') gpu=$CUDA_VISIBLE_DEVICES ===" | tee "$LOGDIR/selfcheck-$DATE.log"
( cd "$WORKDIR" && "$PY" - <<'PYEOF' 2>&1 | tee -a "$LOGDIR/selfcheck-$DATE.log"
import sys
ok = True
import triton
print("triton", triton.__version__)
assert triton.__version__.startswith("3.6"), "unexpected triton version"
try:
    import triton.backends.mars as mb
    print("triton.backends.mars OK:", getattr(mb, "__file__", "?"))
except Exception as e:
    ok = False; print("FAIL triton.backends.mars:", e)
try:
    from triton._C import libtriton  # noqa: F401
    print("triton._C.libtriton OK")
except Exception as e:
    ok = False; print("FAIL triton._C.libtriton:", e)
try:
    from triton import knobs
    print("knobs.mars.use_hpcc =", knobs.mars.use_hpcc)
except Exception as e:
    print("knobs check failed (non-fatal):", e)
for mod, attr in (("triton.backends.mars.driver", "HpccDriver"),
                  ("triton.backends.mars.compiler", "HPCCBackend")):
    try:
        m = __import__(mod, fromlist=[attr]); getattr(m, attr)
        print("%s.%s OK" % (mod, attr))
    except Exception as e:
        print("WARN %s.%s: %s" % (mod, attr, e))
print("SELFCHECK", "OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
PYEOF
)
rc1=${PIPESTATUS[0]}

echo "=== flagtree [2] kernel-level verify (expect SUMMARY 8/8 PASS) ===" | tee "$LOGDIR/verify-$DATE.log"
( cd "$WORKDIR" && "$PY" "$VERIFY_SCRIPT" ) 2>&1 | tee -a "$LOGDIR/verify-$DATE.log"
rc2=${PIPESTATUS[0]}

{
  printf '{"suite": "import-selfcheck", "exit_code": %d, "log": "selfcheck-%s.log"}\n' "$rc1" "$DATE"
  printf '{"suite": "kernel-verify", "exit_code": %d, "expected": "SUMMARY 8/8 PASS", "log": "verify-%s.log"}\n' "$rc2" "$DATE"
} > "$JSONL"

echo "=== summary ===" | tee -a "$LOGDIR/summary-$DATE.log"
echo "[1] import selfcheck rc=$rc1  expected: OK" | tee -a "$LOGDIR/summary-$DATE.log"
echo "[2] kernel verify    rc=$rc2  expected: SUMMARY 8/8 PASS (vs torch eager; vendor wheel 8/8 historical)" | tee -a "$LOGDIR/summary-$DATE.log"
grep -E "SUMMARY|PASS|FAIL" "$LOGDIR/verify-$DATE.log" | tail -5 | tee -a "$LOGDIR/summary-$DATE.log" || true
echo "RUNTESTS-DONE flagtree rc=$((rc1 + rc2))"
exit $((rc1 + rc2))
