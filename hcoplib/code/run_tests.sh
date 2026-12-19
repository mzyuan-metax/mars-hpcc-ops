#!/bin/bash
# run_tests.sh — hcoplib 算子单测复现脚本（mars-hpcc-ops，风格对齐 torch/code/run_all.sh）
#
# 两段式：
#   [1] 导入期自检：六扩展模块加载 + hcoplib_version（版本兼容校验）
#   [2] 算子单测：pytest unit_test/（pyproject 默认 "-m 'not full'" 跳过扩展用例）
#       期望 14/14 全 PASS（历史口径；含 vllm 栈装毕复跑的 test_vllm_gptq_gemm 5 passed）
#
# 环境变量（按需覆盖；脚本与日志中不落 IP/凭据/内网路径）：
#   REPO_DIR            hcoplib 源码仓根目录（含 unit_test/ 与 env.sh）      [必填]
#   VENV                hcoplib-venv（安装了 hcoplib 的环境）                [必填*]
#   PYTHON              直接指定 python 解释器（优先于 VENV 推导）            [可选]
#   HPCC_PATH           Mars HTHPCC SDK 根目录                               [默认 /opt/hpcc]
#   CUDA_VISIBLE_DEVICES 使用的 GPU 编号                                     [默认 0]
#   ENV_SCRIPT          环境脚本名（env.sh 或 env_local.sh，仓库根 source）   [默认 env.sh]
#   FULL_MARKER         =1 时 pytest 加 "-m full"（含扩展用例）               [默认 0]
#   OUTDIR              结果输出目录                                         [默认 <repo>/results/<日期>]
# * VENV/PYTHON 至少其一可用。
set -u
set -o pipefail

: "${REPO_DIR:?set REPO_DIR to the hcoplib source checkout (contains unit_test/ and env.sh)}"
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
: "${CUDA_VISIBLE_DEVICES:=0}"; export CUDA_VISIBLE_DEVICES
: "${ENV_SCRIPT:=env.sh}"
: "${FULL_MARKER:=0}"

if [ -n "${PYTHON:-}" ]; then PY="$PYTHON"
elif [ -n "${VENV:-}" ] && [ -x "${VENV}/bin/python" ]; then PY="${VENV}/bin/python"
else PY="$(command -v python3)"; fi

# 环境脚本须 source（cmake_hpcc/工具链/HPCC_PATH 上 PATH；venv bin 亦须在 PATH）
if [ -f "$REPO_DIR/$ENV_SCRIPT" ]; then
  echo "env script present: $ENV_SCRIPT (assemble PATH/LD from HPCC_PATH + VENV below; GPTQ Marlin switch differs between env.sh/env_local.sh)"
else
  echo "WARNING: $ENV_SCRIPT not found under REPO_DIR — cmake_hpcc may be missing from PATH"
fi
if [ -n "${VENV:-}" ] && [ -d "${VENV}/bin" ]; then
  export PATH="${VENV}/bin:$HPCC_PATH/tools/cu-bridge/tools:$HPCC_PATH/bin:$HPCC_PATH/htgpu_llvm/bin:$PATH"
  export LD_LIBRARY_PATH="$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64:${LD_LIBRARY_PATH:-}"
fi

HERE="$(cd "$(dirname "$0")" && pwd)"
DATE="$(date +%F)"
OUTDIR="${OUTDIR:-$HERE/../results/$DATE}"
LOGDIR="$HERE/../logs/$DATE"
mkdir -p "$OUTDIR" "$LOGDIR"
JSONL="$OUTDIR/hcoplib.jsonl"

# 测试须在不会遮蔽已安装包的工作目录运行
WORKDIR="$(mktemp -d)"; trap 'rm -rf "$WORKDIR"' EXIT

echo "=== hcoplib [1] import selfcheck $(date '+%F %T') gpu=$CUDA_VISIBLE_DEVICES ===" | tee "$LOGDIR/selfcheck-$DATE.log"
( cd "$WORKDIR" && "$PY" -c "import hcoplib, hcoplib.op, hcoplib._C, hcoplib._moe_C, hcoplib.sgl_kernel, hcoplib.sgl_grouped_gemm_cuda, hcoplib.lmdeploy; print('import ok')" ) 2>&1 | tee -a "$LOGDIR/selfcheck-$DATE.log"
rc1=${PIPESTATUS[0]}
( cd "$WORKDIR" && { command -v hcoplib_version >/dev/null 2>&1 && hcoplib_version || "$PY" -c "import hcoplib; print('hcoplib', getattr(hcoplib, '__version__', '?'))"; } ) 2>&1 | tee -a "$LOGDIR/selfcheck-$DATE.log"
rc1v=${PIPESTATUS[0]}
rc1=$((rc1 + rc1v))

echo "=== hcoplib [2] unit tests (expect 14/14) ===" | tee "$LOGDIR/pytest-unit_test-$DATE.log"
MARK_ARG=""
[ "$FULL_MARKER" = "1" ] && MARK_ARG="-m full"
( cd "$REPO_DIR" && "$PY" -m pytest unit_test/ -q $MARK_ARG --junitxml="$OUTDIR/junit.xml" ) 2>&1 | tee -a "$LOGDIR/pytest-unit_test-$DATE.log"
rc2=${PIPESTATUS[0]}

# junit XML → JSONL（逐用例一行，无额外依赖）
if [ -f "$OUTDIR/junit.xml" ]; then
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
fi

echo "=== summary ===" | tee -a "$LOGDIR/summary-$DATE.log"
echo "[1] import selfcheck rc=$rc1  expected: import ok + 6 modules load" | tee -a "$LOGDIR/summary-$DATE.log"
echo "[2] unit_test        rc=$rc2  expected (historical): 14/14 PASS (default marker 'not full')" | tee -a "$LOGDIR/summary-$DATE.log"
grep -E "passed|failed|error" "$LOGDIR/pytest-unit_test-$DATE.log" | tail -3 | tee -a "$LOGDIR/summary-$DATE.log"
echo "RUNTESTS-DONE hcoplib rc=$((rc1 + rc2))"
exit $((rc1 + rc2))
