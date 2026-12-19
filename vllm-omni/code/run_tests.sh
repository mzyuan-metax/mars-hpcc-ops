#!/bin/bash
# run_tests.sh — vllm-omni-mars 插件复现（Mars HTHPCC 真卡）
# 内容：① 插件入口探针（entry_points 组）② 可选生成 e2e（OMNI_E2E=1 + OMNI_MODEL：
#       vllm-omni serve --omni 后台起服 → 端口等待 → /v1/images/generations → 杀进程）
# 用法：bash run_tests.sh
# 可覆盖环境变量（不含 IP/凭据/内网绝对路径）：
#   VENV       测试 venv（按目标时代选 omni0xx-venv；必须显式指定）
#   HPCC_PATH  Mars SDK 根（默认 /opt/hpcc）
#   OMNI_E2E   1=跑生成 e2e 层（缺省 0 跳过）
#   OMNI_MODEL e2e 模型目录（OMNI_E2E=1 时必填）
#   OMNI_EXTRA e2e 附加 serve 参数（如 --cfg-parallel-size 2 / --diffusion-offload-config ...）
#   PORT       服务端口（默认 8000）
#   OUTDIR     结果/日志输出目录（默认 ./out-vllm-omni）
set -u

: "${VENV:?set VENV to the omni0xx-venv matching the target release train}"
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export PATH=$HPCC_PATH/bin:$VENV/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/ompi/lib:$HPCC_PATH/htgpu_llvm/lib:${LD_LIBRARY_PATH:-}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export USE_HUB_KERNELS=${USE_HUB_KERNELS:-NO}   # transformers 5.x hub-kernel 离线获取在 mars 上崩溃

OUTDIR=${OUTDIR:-./out-vllm-omni}
mkdir -p "$OUTDIR"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$OUTDIR/$STAMP.log
JSONL=$OUTDIR/$STAMP.jsonl
: > "$JSONL"

record() { # record <suite> <case> <rc>
  printf '{"project":"vllm-omni","suite":"%s","case":"%s","rc":%d,"ts":"%s"}\n' \
    "$1" "$2" "$3" "$(date -u +%FT%TZ)" >> "$JSONL"
}

[ -x "$VENV/bin/python" ] || { echo "ERROR: venv python 不存在: $VENV/bin/python"; exit 2; }
PY=$VENV/bin/python

# ---------- ① 插件入口探针 ----------
echo "=== omni-plugin-probe ===" | tee -a "$LOG"
out=$("$PY" -c 'from importlib.metadata import entry_points; print(entry_points(group="vllm_omni.platform_plugins"))' 2>&1)
rc=$?
echo "$out" | tee -a "$LOG"
if [ $rc -eq 0 ] && echo "$out" | grep -q "vllm_omni_mars"; then
  record "plugin-probe" "entry-points" 0
else
  record "plugin-probe" "entry-points" 1
fi

# ---------- ② 生成 e2e（可选） ----------
if [ "${OMNI_E2E:-0}" = "1" ]; then
  : "${OMNI_MODEL:?set OMNI_MODEL to a model dir when OMNI_E2E=1}"
  PORT=${PORT:-8000}
  echo "=== omni-generation-e2e (serve $OMNI_MODEL, port $PORT) ===" | tee -a "$LOG"
  # shellcheck disable=SC2086
  "$VENV/bin/vllm-omni" serve "$OMNI_MODEL" --omni --port "$PORT" ${OMNI_EXTRA:-} >>"$LOG" 2>&1 &
  SERVE_PID=$!
  up=0
  for i in $(seq 1 180); do
    if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then exec 3>&- 3<&-; up=1; break; fi
    kill -0 "$SERVE_PID" 2>/dev/null || break
    sleep 5
  done
  if [ "$up" = "1" ]; then
    code=$(curl -s -o "$OUTDIR/$STAMP.e2e.json" -w "%{http_code}" "http://127.0.0.1:$PORT/v1/images/generations" \
      -H "Content-Type: application/json" \
      -d '{"model":"'"$OMNI_MODEL"'","prompt":"a cute orange cat sitting on a windowsill","size":"1024x1024","n":1,"response_format":"b64_json"}')
    echo "e2e http_code=$code" | tee -a "$LOG"
    if [ "$code" = "200" ] && grep -q "b64_json" "$OUTDIR/$STAMP.e2e.json"; then rc=0; else rc=1; fi
  else
    echo "e2e: server did not come up" | tee -a "$LOG"
    rc=1
  fi
  kill "$SERVE_PID" 2>/dev/null; wait "$SERVE_PID" 2>/dev/null
  record "generation-e2e" "serve+t2i" "$rc"
else
  echo "OMNI_E2E 未开启；跳过生成 e2e 层（OMNI_E2E=1 + OMNI_MODEL 启用）" | tee -a "$LOG"
fi

echo "=== summary ==="
cat "$JSONL"
echo "RUNTESTS-DONE vllm-omni"
