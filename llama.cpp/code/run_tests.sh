#!/bin/bash
# run_tests.sh — llama.cpp-mars 复现（Mars HTHPCC 真卡）
# 内容：① test-backend-ops 算子套件（-b HPCC0 -b HPCC1 -b CPU；历史基线 28015/28015）
#       ② 可选 e2e（LLAMA_SERVER + GGUF：llama-server 后台起服 → /health 等待 →
#          一次 /v1/chat/completions → 杀进程）
# 用法：bash run_tests.sh
# 可覆盖环境变量（不含 IP/凭据/内网绝对路径）：
#   LLAMA_BIN      test-backend-ops 二进制路径（默认 $HOME/llama.cpp-mars/build/bin/test-backend-ops）
#   LLAMA_SERVER   llama-server 二进制路径（e2e 层用；缺省与 LLAMA_BIN 同目录）
#   GGUF           e2e 模型 .gguf 文件路径（e2e 层必填；指向具体文件，目录不自动扫描）
#   HPCC_PATH      Mars SDK 根（默认 /opt/hpcc）
#   BACKENDS       test-backend-ops 后端参数（默认 "-b HPCC0 -b HPCC1 -b CPU"）
#   PORT           e2e 服务端口（默认 8080）
#   OUTDIR         结果/日志输出目录（默认 ./out-llama.cpp）
set -u

LLAMA_BIN=${LLAMA_BIN:-$HOME/llama.cpp-mars/build/bin/test-backend-ops}
LLAMA_SERVER=${LLAMA_SERVER:-$(dirname "$LLAMA_BIN")/llama-server}
BACKENDS=${BACKENDS:--b HPCC0 -b HPCC1 -b CPU}
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:${LD_LIBRARY_PATH:-}

OUTDIR=${OUTDIR:-./out-llama.cpp}
mkdir -p "$OUTDIR"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$OUTDIR/$STAMP.log
JSONL=$OUTDIR/$STAMP.jsonl
: > "$JSONL"

record() { # record <suite> <case> <rc>
  printf '{"project":"llama.cpp","suite":"%s","case":"%s","rc":%d,"ts":"%s"}\n' \
    "$1" "$2" "$3" "$(date -u +%FT%TZ)" >> "$JSONL"
}

# ---------- ① test-backend-ops 算子套件 ----------
if [ -x "$LLAMA_BIN" ]; then
  echo "=== llama-test-backend-ops ($BACKENDS) ===" | tee -a "$LOG"
  # shellcheck disable=SC2086
  "$LLAMA_BIN" $BACKENDS 2>&1 | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  record "backend-ops" "HPCC0+HPCC1+CPU" "$rc"
  # 提取计数/失败行落 summary（历史基线：0 failures，28015/28015）
  grep -iE '([0-9]+ */ *[0-9]+|fail|pass)' "$LOG" | tail -5 > "$OUTDIR/$STAMP.summary" || true
else
  echo "ERROR: test-backend-ops 不存在或不可执行: $LLAMA_BIN（二进制路径待确认，经 LLAMA_BIN 注入）" | tee -a "$LOG"
  record "backend-ops" "HPCC0+HPCC1+CPU" 127
fi

# ---------- ② e2e（可选） ----------
if [ -n "${GGUF:-}" ]; then
  : "${LLAMA_SERVER:?set LLAMA_SERVER when GGUF is provided}"
  [ -f "$GGUF" ] || { echo "ERROR: GGUF 不存在: $GGUF"; exit 2; }
  [ -x "$LLAMA_SERVER" ] || { echo "ERROR: llama-server 不存在: $LLAMA_SERVER"; exit 2; }
  PORT=${PORT:-8080}
  echo "=== llama-server-e2e ($GGUF, port $PORT) ===" | tee -a "$LOG"
  "$LLAMA_SERVER" -m "$GGUF" -ngl 99 --host 127.0.0.1 --port "$PORT" -c 2048 >>"$LOG" 2>&1 &
  SERVE_PID=$!
  up=0
  for i in $(seq 1 120); do
    hc=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/health" 2>/dev/null || true)
    [ "$hc" = "200" ] && { up=1; break; }
    kill -0 "$SERVE_PID" 2>/dev/null || break
    sleep 5
  done
  if [ "$up" = "1" ]; then
    code=$(curl -s -o "$OUTDIR/$STAMP.e2e.json" -w "%{http_code}" "http://127.0.0.1:$PORT/v1/chat/completions" \
      -H "Content-Type: application/json" \
      -d '{"messages":[{"role":"user","content":"The capital of France is"}],"max_tokens":16,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}')
    echo "e2e http_code=$code" | tee -a "$LOG"
    if [ "$code" = "200" ] && grep -q '"content"' "$OUTDIR/$STAMP.e2e.json"; then rc=0; else rc=1; fi
  else
    echo "e2e: server did not come up" | tee -a "$LOG"
    rc=1
  fi
  kill "$SERVE_PID" 2>/dev/null; wait "$SERVE_PID" 2>/dev/null
  record "server-e2e" "chat-completions" "$rc"
else
  echo "GGUF 未提供；跳过 e2e 层（GGUF=<model>.gguf 启用）" | tee -a "$LOG"
fi

echo "=== summary ==="
cat "$JSONL"
cat "$OUTDIR/$STAMP.summary" 2>/dev/null
echo "RUNTESTS-DONE llama.cpp"
