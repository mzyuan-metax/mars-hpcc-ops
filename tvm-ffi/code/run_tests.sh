#!/bin/bash
# run_tests.sh — tvm-ffi-mars hpcc 设备类型探针复现（Mars HTHPCC 真卡）
# 内容：① Device('hpcc', 0) 构造 ② DLDeviceType.kDLHPCC 枚举映射（精确输出匹配）
# 用法：bash run_tests.sh
# 可覆盖环境变量（不含 IP/凭据/内网绝对路径）：
#   VENV      测试 venv（默认 $HOME/tvmffi-test-venv）
#   HPCC_PATH Mars SDK 根（默认 /opt/hpcc）
#   OUTDIR    结果/日志输出目录（默认 ./out-tvm-ffi）
set -u

VENV=${VENV:-$HOME/tvmffi-test-venv}
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export LD_LIBRARY_PATH=$HPCC_PATH/lib:${LD_LIBRARY_PATH:-}

OUTDIR=${OUTDIR:-./out-tvm-ffi}
mkdir -p "$OUTDIR"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$OUTDIR/$STAMP.log
JSONL=$OUTDIR/$STAMP.jsonl
: > "$JSONL"

record() { # record <suite> <case> <rc>
  printf '{"project":"tvm-ffi","suite":"%s","case":"%s","rc":%d,"ts":"%s"}\n' \
    "$1" "$2" "$3" "$(date -u +%FT%TZ)" >> "$JSONL"
}

check() { # check <case> <expected> <cmd...>
  local case=$1 expected=$2; shift 2
  local out rc
  out=$("$@" 2>&1); rc=$?
  echo "$out" >> "$LOG"
  if [ $rc -eq 0 ] && [ "$out" = "$expected" ]; then
    record "probe" "$case" 0
  else
    echo "MISMATCH $case: got [$out] want [$expected] (rc=$rc)" | tee -a "$LOG"
    record "probe" "$case" 1
  fi
}

[ -x "$VENV/bin/python" ] || { echo "ERROR: venv python 不存在: $VENV/bin/python"; exit 2; }
PY=$VENV/bin/python

echo "=== tvm-ffi probes ===" | tee -a "$LOG"
check "device-hpcc" "device(type='hpcc', index=0)" \
  "$PY" -c "import tvm_ffi; print(tvm_ffi.Device('hpcc', 0))"
check "dldevtype-kdlhpcc" "<DLDeviceType.kDLHPCC: 19>" \
  "$PY" -c "import tvm_ffi; print(tvm_ffi.DLDeviceType.kDLHPCC)"

echo "=== summary ==="
cat "$JSONL"
echo "RUNTESTS-DONE tvm-ffi"
