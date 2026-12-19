#!/bin/bash
# run_tests.sh — torchaudio 功能验证复现脚本（mars-hpcc-ops，风格对齐 torch/code/run_all.sh）
#
# 运行 torchaudio-mars 仓库根的功能验证脚本 test_torchaudio_mars.py（6 项判过标准，见 README §3）。
# 前提：torchaudio wheel（8 个 .so）已安装到目标 Python 环境。
# 注意：sox effects 项需环境提供**真实 libsox.so**（仓库内为链接 stub，运行会段错误）——
#       用 SOX_LIB_DIR 指向真实 libsox.so 所在目录；未提供时 sox 项预期 SKIP/失败并单独标注。
#
# 环境变量（按需覆盖；脚本与日志中不落 IP/凭据/内网路径）：
#   REPO_DIR            torchaudio-mars 源码仓根目录（含 test_torchaudio_mars.py） [必填]
#   VENV                安装了 torchaudio 的 Python 环境                        [必填*]
#   PYTHON              直接指定 python 解释器（优先于 VENV 推导）                [可选]
#   HPCC_PATH           Mars HTHPCC SDK 根目录                                  [默认 /opt/hpcc]
#   SOX_LIB_DIR         真实 libsox.so 所在目录（sox 项运行依赖）                [可选]
#   CUDA_VISIBLE_DEVICES 使用的 GPU 编号                                        [默认 0]
#   OUTDIR              结果输出目录                                            [默认 <repo>/results/<日期>]
# * VENV/PYTHON 至少其一可用。
set -u
set -o pipefail

: "${REPO_DIR:?set REPO_DIR to the torchaudio-mars source checkout (contains test_torchaudio_mars.py)}"
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export PATH="$HPCC_PATH/bin:$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/ffmpeg/bin:${PATH:-}"
: "${CUDA_VISIBLE_DEVICES:=0}"; export CUDA_VISIBLE_DEVICES

if [ -n "${PYTHON:-}" ]; then PY="$PYTHON"
elif [ -n "${VENV:-}" ] && [ -x "${VENV}/bin/python" ]; then PY="${VENV}/bin/python"
else PY="$(command -v python3)"; fi

# 运行期库路径：真实 libsox（可选）+ SDK ffmpeg + 工具链 + venv 内 torch/lib
if [ -n "${SOX_LIB_DIR:-}" ] && [ -d "${SOX_LIB_DIR}" ]; then
  export LD_LIBRARY_PATH="$SOX_LIB_DIR:${LD_LIBRARY_PATH:-}"
  echo "sox: using real libsox.so from SOX_LIB_DIR"
else
  echo "WARNING: SOX_LIB_DIR not set — sox effects items need a real libsox.so (repo ships link-stub only)"
fi
for d in "$HPCC_PATH/ffmpeg/lib" "$HPCC_PATH/ffmpeg/thirdparty/lib" \
         "$HPCC_PATH/htgpu_llvm/lib" "$HPCC_PATH/lib" "$HPCC_PATH/ompi/lib"; do
  [ -d "$d" ] && export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"
done
if [ -n "${VENV:-}" ]; then
  for d in "${VENV}"/lib/python3.*/site-packages/torch/lib; do
    [ -d "$d" ] && export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"
  done
fi

# 扩展加载预检（核心 + CUCTC；sox stub 加载可能成功但调用会崩，故预检只查核心两件）
"$PY" - <<'PYEOF' 2>&1 | tee /dev/stderr
import importlib
for m in ("torchaudio", "torchaudio._torchaudio", "torchaudio._torchaudio_sox"):
    try:
        importlib.import_module(m)
        print("load ok:", m)
    except Exception as e:
        print("FAIL:", m, "->", e)
PYEOF

HERE="$(cd "$(dirname "$0")" && pwd)"
DATE="$(date +%F)"
OUTDIR="${OUTDIR:-$HERE/../results/$DATE}"
LOGDIR="$HERE/../logs/$DATE"
mkdir -p "$OUTDIR" "$LOGDIR"
LOG="$LOGDIR/test_torchaudio_mars-$DATE.log"
JSONL="$OUTDIR/torchaudio.jsonl"

echo "=== torchaudio functional tests $(date '+%F %T') gpu=$CUDA_VISIBLE_DEVICES ===" | tee "$LOG"
( cd "$REPO_DIR" && "$PY" test_torchaudio_mars.py ) 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}

{
  printf '{"suite": "test_torchaudio_mars", "exit_code": %d, "expected": "6/6 (sox items need real libsox.so)", "sox_lib_dir_set": %s, "log": "test_torchaudio_mars-%s.log"}\n' \
    "$rc" "$([ -n "${SOX_LIB_DIR:-}" ] && echo true || echo false)" "$DATE"
} > "$JSONL"
grep -E "PASS|FAIL|SKIP|diff" "$LOG" | tail -30 >> "$JSONL" 2>/dev/null || true

echo "=== summary ===" | tee -a "$LOG"
grep -E "PASS|FAIL|SKIP" "$LOG" | tail -12 | tee -a "$LOG"
echo "expected (historical, AGENTS.md): 6/6 — ext load / CUCTC vs torch CTC (2/2) / wav roundtrip <1e-4 / sox speed+gain / kaldi fbank / resample" | tee -a "$LOG"
echo "sox gate: repo libsox.so is a link-stub; real libsox.so required at runtime (SOX_LIB_DIR)" | tee -a "$LOG"
echo "RUNTESTS-DONE torchaudio rc=$rc"
exit "$rc"
