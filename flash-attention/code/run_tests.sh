#!/bin/bash
# run_tests.sh — flash-attention 算子测试复现（Mars HTHPCC 真卡）
# 内容：① 主包 flash_attn fwd/bwd vs 参考注意力（生成 JSONL 逐用例记录）
#       ② 四子包 tools/test_fa_subs.py（缺省全部子包）
# 用法：bash run_tests.sh
# 可覆盖环境变量（不含 IP/凭据/内网绝对路径）：
#   VENV    测试 venv（默认 $HOME/venv-fa-subs；主包检查用 FA_VENV，默认 $HOME/fa-venv）
#   TREE    移植仓库源码树根（默认 $HOME/flash-attention-mars）
#   HPCC_PATH  Mars SDK 根（默认 /opt/hpcc）
#   OUTDIR  结果/日志输出目录（默认 ./out-flash-attention）
set -u

VENV=${VENV:-$HOME/venv-fa-subs}
FA_VENV=${FA_VENV:-$HOME/fa-venv}
TREE=${TREE:-$HOME/flash-attention-mars}
: "${HPCC_PATH:=/opt/hpcc}"
export HPCC_PATH
export PATH=$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64:${LD_LIBRARY_PATH:-}
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

OUTDIR=${OUTDIR:-./out-flash-attention}
mkdir -p "$OUTDIR"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$OUTDIR/$STAMP.log
JSONL=$OUTDIR/$STAMP.jsonl
: > "$JSONL"

record() { # record <suite> <case> <rc> [extra-json]
  printf '{"project":"flash-attention","suite":"%s","case":"%s","rc":%d%s,"ts":"%s"}\n' \
    "$1" "$2" "$3" "${4:-}" "$(date -u +%FT%TZ)" >> "$JSONL"
}

[ -x "$FA_VENV/bin/python" ] || { echo "ERROR: 主包 venv python 不存在: $FA_VENV/bin/python"; exit 2; }
[ -x "$VENV/bin/python" ]    || { echo "ERROR: 子包 venv python 不存在: $VENV/bin/python"; exit 2; }
[ -f "$TREE/tools/test_fa_subs.py" ] || { echo "ERROR: 源码树缺少 tools/test_fa_subs.py: $TREE"; exit 2; }

# ---------- ① 主包 fwd/bwd vs 参考 ----------
CHECK=$OUTDIR/fa_main_check.py
cat > "$CHECK" <<'PYEOF'
import json, sys, torch
from flash_attn import flash_attn_func

torch.manual_seed(0)
dev = "cuda"

def ref(q, k, v, causal):
    s = (q.float() @ k.float().transpose(-1, -2)) / (q.shape[-1] ** 0.5)
    if causal:
        n, m = s.shape[-2], s.shape[-1]
        mask = torch.triu(torch.ones(n, m, device=s.device, dtype=torch.bool), 1)
        s = s.masked_fill(mask, float("-inf"))
    return torch.softmax(s, dim=-1) @ v.float()

results = []
# 前向：kernel vs 参考 softmax(QK^T/sqrt(d))V
for dtype in (torch.float16, torch.bfloat16):
    for causal in (False, True):
        q, k, v = (torch.randn(2, 512, 8, 64, device=dev, dtype=dtype) for _ in range(3))
        o = flash_attn_func(q, k, v, causal=causal)
        d = (o.float() - ref(q, k, v, causal)).abs().max().item()
        results.append({"case": f"fwd {dtype} causal={causal}", "max_abs_diff": d})
# 反向：kernel autograd vs torch 参考 autograd
for dtype in (torch.float16, torch.bfloat16):
    q, k, v = (torch.randn(1, 256, 4, 64, device=dev, dtype=dtype, requires_grad=True) for _ in range(3))
    g = torch.randn(1, 256, 4, 64, device=dev, dtype=dtype)
    flash_attn_func(q, k, v, causal=True).backward(g)
    kg = (q.grad.clone(), k.grad.clone(), v.grad.clone())
    q2, k2, v2 = (t.detach().requires_grad_() for t in (q, k, v))
    ref(q2, k2, v2, True).backward(g)
    d = max((kg[i].float() - t.grad.float()).abs().max().item() for i, t in enumerate((q2, k2, v2)))
    results.append({"case": f"bwd {dtype} causal=True", "max_abs_diff": d})

worst = max(r["max_abs_diff"] for r in results)
for r in results:
    print(json.dumps(r))
print(f"FA-MAIN-CHECK-DONE worst={worst:.3e}")
sys.exit(0 if worst < 5e-2 else 1)
PYEOF

echo "=== fa-main (fwd/bwd vs reference) ===" | tee -a "$LOG"
"$FA_VENV/bin/python" "$CHECK" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
record "fa-main" "fwd/bwd-vs-reference" "$rc"

# ---------- ② 四子包 test_fa_subs.py ----------
echo "=== fa-subs (tools/test_fa_subs.py, all) ===" | tee -a "$LOG"
( cd "$TREE" && "$VENV/bin/python" tools/test_fa_subs.py ) 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
record "fa-subs" "test_fa_subs" "$rc"

echo "=== summary ==="
cat "$JSONL"
echo "RUNTESTS-DONE flash-attention"