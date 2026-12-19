# flash-attn-3 算子真卡测试结果（2026-12-19）

**环境**：Mars GPU 真机（双卡，CUDA_VISIBLE_DEVICES=0），HPCC 3.10.2.6，torch 2.13.0+mars3.10.2.6
**入口**：`python tests/fa3_e2e.py`（venv-fa3-port，源码树 fa3-port-src/flash-attn3-mars）
**日志**：`../logs/2026-12-19/fa3-e2e-2026-12-19.log`

## 结果与覆盖率

| 测试面 | 结果 | 覆盖率 |
|---|---|---|
| FA3 公共 API e2e（fa3_e2e.py，32 检查项） | 32/32，0 FAIL（ALL PASS） | 100% |

## 支持清单（本轮实测通过）

- FA3 公共 API 6 函数（纯 Python 适配层，路由至 flash_attn 2.6.3 三入口）：forward 路径全检查项通过。
- `fp16 + descale`：忽略 descale，diff=0。
- `attention_chunk` / `num_splits` / `pack_gqa` / `sm_margin`：no-op 语义正确（diff=0.0e+00）。
- fp16/bf16 前向、causal/non-causal、GQA/MQA 路由与 FA2 行为一致。

## 不支持 / 已知限制（来源 AGENTS.md）

1. **forward-only**：FA3 适配层仅前向；反向梯度不在公共 API 契约内（backward 相关参数为 no-op）。
2. fp8 路径依赖新一代硬件门控（同 FA2）。
3. 适配层为公共 API 契约蓝图（厂商 wheel 对齐），非独立 kernel 实现——实际计算由 flash_attn 2.6.3 承载。

## 备注

- 复现：`../code/run_tests.sh`（VENV/TREE/HPCC_PATH/OUTDIR 可覆盖）。
- 版本线对齐厂商命名（3.0.0+mars3.10.2.6torch2.13）。