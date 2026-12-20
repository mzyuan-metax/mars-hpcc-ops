# llama.cpp 算子真卡测试结果（2026-12-20）

**环境**：Mars GPU 真机（双卡），HPCC 3.10.2.6
**入口**：`./test-backend-ops -b HPCC0 -b HPCC1 -b CPU`（llama-mars，GGML 全算子面）
**日志**：`../logs/2026-12-20/test-backend-ops-2026-12-20.log`（31158 行，已泛化/去色码）

## 结果与覆盖率

| 测试面 | 结果 | 覆盖率 |
|---|---|---|
| test-backend-ops 全 GGML 算子面（HPCC0 + HPCC1 + CPU 三后端） | **28015/28015 tests passed，3/3 backends passed，0 FAIL** | 100% |

> 覆盖 GGML 全部算子族（GET_ROWS、CONV_3D、MUL_MAT、LIGHTNING_INDEXER 等）× 数据类型（f32/f16/bf16 等）× 形状组合，逐用例 OK。HPCC0/HPCC1 为 Mars GPU 后端，CPU 为参考后端——GPU 与 CPU 逐字节/数值对拍一致。

## 支持清单（本轮实测通过）

- 全部 GGML 算子后端实现（HPCC0/HPCC1）：前向/反向、量化类型、各形状组合 28015 用例全过。
- 三后端一致性：HPCC0、HPCC1、CPU 均 OK（3/3 backends passed）。
- 与历史基线一致（test-backend-ops 28015/28015）。

## 不支持 / 已知限制（来源 AGENTS.md）

1. FA f16-f16 KV cache 路径。
2. token_embd q6_K 回退 CPU。
3. 无 VMM / graphs / NCCL（单卡算子面口径）。

## 后续（可选，非本轮）

- server e2e + llama-bench：真卡机已有 `~/llama/models/Qwen3-0.6B-Q4_K_M.gguf`，可跑端到端生成 + 性能基线（历史：pp512 1472.84 t/s）。本轮聚焦 test-backend-ops 算子面，未含 server e2e。

## 备注

- 复现：`../code/run_tests.sh`（LLAMA_BIN 注入 test-backend-ops 路径）。
- 构建：GGML_USE_HIP + GGML_USE_HPCC 双宏 vendor shim（9 文件/309 行），手工 htcc 与 cu-bridge CMake 双路径（见 AGENTS.md）。