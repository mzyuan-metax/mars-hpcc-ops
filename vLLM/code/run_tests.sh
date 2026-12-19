#!/bin/bash
# run_tests.sh — vLLM-mars 插件复现（Mars HTHPCC 真卡）
# 内容：① import 探针（vllm + vllm_mars）② 可选生成 e2e（E2E=1 + VLLM_MODEL：
#       vllm serve --load-format dummy 后台起服 → 健康等待 → 一次 completions → 杀进程）
# 用法：bash run_tests.sh
# 可覆盖环境变量（不含 IP/凭据/内网绝对路径）：
#   VENV       测试 venv（无默认——vLLM 暂无专属 venv，必须显式指定）
#   HPCC_PATH  Mars SDK 根（默认 /opt/hpcc）
#   E2E        1=跑生成 e2e 层（缺省 0 跳过）
#   VLLM_MODEL e2e 模型目录（dummy load-format；E2E=1 时必填）
#   PORT       e2e 服务端口（默认 8000）
#   OUTDIR     结果/日志输出目录（默认 ./out-vllm）
set -u

: "${VENV:?set VENV to the vllm-mars venv (no default; vLLM has no dedicated venv yet)}"
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export PATH=$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$VIRTUAL_ENV/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/ompi/lib:$HPCC_PATH/htgpu_llvm/lib:${LD_LIBRARY_PATH:-}
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-3}

OUTDIR=${OUTDIR:-./out-vllm}
mkdir -p "$OUTDIR"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$OUTDIR/$STAMP.log
JSONL=$OUTDIR/$STAMP.jsonl
: > "$JSONL"

record() { # record <suite> <case> <rc>
  printf '{"project":"vLLM","suite":"%s","case":"%s","rc":%d,"ts":"%s"}\n' \
    "$1" "$2" "$3" "$(date -u +%FT%TZ)" >> "$JSONL"
}

[ -x "$VENV/bin/python" ] || { echo "ERROR: venv python 不存在: $VENV/bin/python"; exit 2; }
PY=$VENV/bin/python

# ---------- ① import 探针 ----------
echo "=== vllm-import-probe ===" | tee -a "$LOG"
"$PY" -c 'import vllm, vllm_mars; print(vllm.__version__, vllm_mars.__version__)' 2>&1 | tee -a "$LOG"
record "import-probe" "vllm+vllm_mars" "${PIPESTATUS[0]}"

# ---------- ② 生成 e2e（可选） ----------
if [ "${E2E:-0}" = "1" ]; then
  : "${VLLM_MODEL:?set VLLM_MODEL to a model dir (dummy load-format) when E2E=1}"
  PORT=${PORT:-8000}
  echo "=== vllm-generation-e2e (serve $VLLM_MODEL, port $PORT) ===" | tee -a "$LOG"
  "$VENV/bin/vllm" serve "$VLLM_MODEL" --load-format dummy --port "$PORT" >>"$LOG" 2>&1 &
  SERVE_PID=$!
  up=0
  for i in $(seq 1 120); do
    if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then exec 3>&- 3<&-; up=1; break; fi
    kill -0 "$SERVE_PID" 2>/dev/null || break
    sleep 5
  done
  if [ "$up" = "1" ]; then
    code=$(curl -s -o "$OUTDIR/$STAMP.e2e.json" -w "%{http_code}" "http://127.0.0.1:$PORT/v1/completions" \
      -H "Content-Type: application/json" \
      -d '{"model":"'"$VLLM_MODEL"'","prompt":"Hello, my name is","max_tokens":8,"temperature":0}')
    echo "e2e http_code=$code" | tee -a "$LOG"
    [ "$code" = "200" ] && rc=0 || rc=1
  else
    echo "e2e: server did not come up" | tee -a "$LOG"
    rc=1
  fi
  kill "$SERVE_PID" 2>/dev/null; wait "$SERVE_PID" 2>/dev/null
  record "generation-e2e" "serve+dummy-completions" "$rc"
else
  echo "E2E 未开启；跳过生成 e2e 层（E2E=1 + VLLM_MODEL 启用）" | tee -a "$LOG"
fi

echo "=== summary ==="
cat "$JSONL"
echo "RUNTESTS-DONE vLLM"
