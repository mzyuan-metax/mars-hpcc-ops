# fast-hadamard-transform 算子真卡测试结果（2026-12-19）

**环境**：Mars GPU 真机（双卡，CUDA_VISIBLE_DEVICES=0），HPCC 3.10.2.6，torch 2.13.0+mars3.10.2.6（fa-venv）
**入口**：`pytest tests/ -q`（源码树 fast-hadamard-mars-src）
**日志**：`../logs/2026-12-19/fast-hadamard-2026-12-19.log`

## 结果与覆盖率

| 测试面 | 结果 | 覆盖率 |
|---|---|---|
| 前向 / 反向 Walsh–Hadamard 变换（维度 1…32768，fp32/fp16/bf16，scipy 参考） | 51 passed（0 failed） | 100% |

## 支持清单（本轮实测通过）

- `fast_hadamard_transform` 前向：全维度（1…32768）、全 dtype（fp32/fp16/bf16），vs scipy 参考一致。
- 反向梯度：全 dtype 通过。
- normalized / unnormalized 变体按测试面通过。

## 不支持 / 已知限制

- **无已知限制**（AGENTS.md 原文「无已知限制」；本轮 51/51 全过佐证）。

## 备注

- 测试参考依赖 scipy（脚本含 WARNING 检查）。
- 复现：`../code/run_tests.sh`。