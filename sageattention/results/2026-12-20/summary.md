# sageattention 算子真卡测试结果（2026-12-20）

**环境**：Mars GPU 真机（单卡，CUDA_VISIBLE_DEVICES=1），HPCC 3.10.2.6，torch 2.13.0+mars（fa-venv + sageattention wheel `--target` 注入）
**入口**：`python tests/test_sageattn.py`（脚本模式：run_int8_grid + run_fp8 + run_fp8_forced；sageattention-mars 源码树）
**日志**：`../logs/2026-12-20/sageattention-2026-12-20.log`

## 结果与覆盖率

| 测试面 | 结果 | 覆盖率 |
|---|---|---|
| SageAttention 量化注意力全测试面（INT8 网格 + FP8 + FP8 强制路径） | **TOTAL: 53/53 passed** | 100% |

> 与历史基线（53/53）一致。脚本模式运行（测试函数为 `__main__` 驱动，非 pytest 参数化）。

## 支持清单（本轮实测通过）

- `sageattn`（主入口：INT8-QK + FP16-PV 量化注意力，GQA/HND/NHD/causal/smooth_k/return_lse）：INT8 网格全过。
- `sageattn_fp8`（FP8 路径）：量化器 roundtrip maxerr=0.015；FP8 默认路径设备门控正确生效（非新一代硬件时按契约 raise）。
- 原生扩展 `sage_attn_cuda`（4 绑定：int8-QK/fp16-PV、int8-QK/fp8-PV、fp8-QK/bf16-PV、构建设备门控标志）。
- 量化器：per_block_int8 + e4m3（Triton）。

## 不支持 / 已知限制（来源 AGENTS.md）

1. **FP8 设备门控**：FP8 路径需新一代 Mars GPU 硬件；当前硬件下默认 raise（本轮验证门控行为正确）。
2. `sageattn_varlen`：NotImplementedError（参照同上游）。
3. head_dim=128：仅前向（forward-only）。
4. bf16 输入 → fp16 输出（ dtype 转换契约）。
5. oracle 修复后存在有意偏离（1/18，Q 尺度自洽）——主口径用 INT8 网格 + stderr 门禁。

## 备注

- 复现：`../code/run_tests.sh`（sageattention wheel `--no-deps --target` 注入 + fa-venv torch；脚本模式运行）。
- FP8 强制路径需 `SAGE_ATTN_FORCE_FP8=1`（本轮默认路径已覆盖门控 + roundtrip）。