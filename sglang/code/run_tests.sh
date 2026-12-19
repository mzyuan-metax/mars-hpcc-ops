#!/bin/bash
# run_tests.sh — sglang-mars 复现（Mars HTHPCC 真卡）
# 内容：① import 探针 ② 可选生成 e2e（SGLANG_E2E=1 + SGLANG_MODEL/TP：
#       sglang.launch_server 后台起服 → 端口等待 → POST /generate → 杀进程）
# 用法：bash run_tests.sh
# 可覆盖环境变量（不含 IP/凭据/内网绝对路径）：
#   VENV        测试 venv（默认 $HOME/sglang-venv）
#   SGLANG_SRC  sglang-mars 源码树根（python/ 子目录所在；可选）
#   HPCC_PATH   Mars SDK 根（默认 /opt/hpcc）
#   CU_BRIDGE   cu-bridge 目录（JIT kernel 编译；写入 CUDA_HOME）
#   SGLANG_E2E  1=跑生成 e2e 层（缺省 0 跳过）
#   SGLANG_MODEL e2e 模型路径（SGLANG_E2E=1 时必填）；TP 默认 1
#   PORT        服务端口（默认 30000）
#   OUTDIR      结果/日志输出目录（默认 ./out-sglang）
set -u

VENV=${VENV:-$HOME/sglang-venv}
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export PATH=$VENV/bin:$HPCC_PATH/bin:$PATH   # triton JIT shells out to ninja (in venv/bin)
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:$VENV/lib/python3.12/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
[ -n "${CU_BRIDGE:-}" ] && export CUDA_HOME="$CU_BRIDGE"
export SGLANG_IS_FLASHINFER_AVAILABLE=${SGLANG_IS_FLASHINFER_AVAILABLE:-false}
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=${SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK:-1}
export SGLANG_GDN_CHUNK_H_NUM_STAGES=${SGLANG_GDN_CHUNK_H_NUM_STAGES:-1}

OUTDIR=${OUTDIR:-./out-sglang}
mkdir -p "$OUTDIR"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$OUTDIR/$STAMP.log
JSONL=$OUTDIR/$STAMP.jsonl
: > "$JSONL"

record() { # record <suite> <case> <rc>
  printf '{"project":"sglang","suite":"%s","case":"%s","rc":%d,"ts":"%s"}\n' \
    "$1" "$2" "$3" "$(date -u +%FT%TZ)" >> "$JSONL"
}

[ -x "$VENV/bin/python" ] || { echo "ERROR: venv python 不存在: $VENV/bin/python"; exit 2; }
PY=$VENV/bin/python

# ---------- ① import 探针 ----------
echo "=== sglang-import-probe ===" | tee -a "$LOG"
"$PY" -c 'import sglang; print(sglang.__version__)' 2>&1 | tee -a "$LOG"
record "import-probe" "import-sglang" "${PIPESTATUS[0]}"

# ---------- ② 生成 e2e（可选） ----------
if [ "${SGLANG_E2E:-0}" = "1" ]; then
  : "${SGLANG_MODEL:?set SGLANG_MODEL when SGLANG_E2E=1}"
  PORT=${PORT:-30000}
  TP=${TP:-1}
  echo "=== sglang-generation-e2e (serve $SGLANG_MODEL, tp=$TP, port $PORT) ===" | tee -a "$LOG"
  "$PY" -m sglang.launch_server --model "$SGLANG_MODEL" --tp "$TP" --port "$PORT" \
    --disable-decode-cuda-graph --disable-prefill-cuda-graph \
    --image-processor-backend pil >>"$LOG" 2>&1 &
  SERVE_PID=$!
  up=0
  for i in $(seq 1 240); do
    if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then exec 3>&- 3<&-; up=1; break; fi
    kill -0 "$SERVE_PID" 2>/dev/null || break
    sleep 5
  done
  if [ "$up" = "1" ]; then
    # 等服务就绪（/health 200）后再发请求
    for i in $(seq 1 120); do
      hc=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/health" 2>/dev/null || true)
      [ "$hc" = "200" ] && break
      sleep 5
    done
    code=$(curl -s -o "$OUTDIR/$STAMP.e2e.json" -w "%{http_code}" "http://127.0.0.1:$PORT/generate" \
      -H "Content-Type: application/json" \
      -d '{"text":"The capital of France is","sampling_params":{"temperature":0,"max_new_tokens":16}}')
    echo "e2e http_code=$code" | tee -a "$LOG"
    if [ "$code" = "200" ] && grep -q '"text"' "$OUTDIR/$STAMP.e2e.json"; then rc=0; else rc=1; fi
  else
    echo "e2e: server did not come up" | tee -a "$LOG"
    rc=1
  fi
  kill "$SERVE_PID" 2>/dev/null; wait "$SERVE_PID" 2>/dev/null
  record "generation-e2e" "launch+generate" "$rc"
else
  echo "SGLANG_E2E 未开启；跳过生成 e2e 层（SGLANG_E2E=1 + SGLANG_MODEL 启用）" | tee -a "$LOG"
fi

echo "=== summary ==="
cat "$JSONL"
echo "RUNTESTS-DONE sglang"
