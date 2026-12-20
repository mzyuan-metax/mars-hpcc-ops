# causal-conv1d 算子真卡测试结果（2026-12-20）

**环境**：Mars GPU 真机（单卡，CUDA_VISIBLE_DEVICES=0），HPCC 3.10.2.6，torch 2.13.0+mars（fa-venv + causal-conv1d wheel `--target` 注入）
**入口**：`pytest tests/test_causal_conv1d.py -q`（causal-conv1d-mars-src）
**日志**：`../logs/2026-12-20/causal-conv1d-2026-12-20.log`

## 结果与覆盖率

| 测试面 | 结果 | 覆盖率 |
|---|---|---|
| causal_conv1d 全测试面（fwd/bwd/update，含 varlen） | **9404 passed / 81 failed / 3888 skipped**（70s） | 主口径 9404/(9404+81) ≈ 99.1% |

> 81 个 failed **全部为 varlen dweight 已知限制**（梯度 ~2e-3 超 atol=1e-3，AGENTS.md 记载），非新增缺陷；3888 skipped 为不适用形状/ dtype 组合。与历史基线（9404 passed）一致。

## 支持清单（本轮实测通过）

- `causal_conv1d_fwd` / `causal_conv1d_bwd` / `causal_conv1d_update`：全 dtype（fp16/bf16/fp32）、全形状组合。
- dx / dbias 反向面：通过。
- 非 varlen 路径：通过。
- 纯 CUDA extension 经 cu-bridge（nvcc/gnu→cucc→htcc）构建产物。

## 不支持 / 已知限制（来源 AGENTS.md）

1. **varlen dweight 精度**：梯度 ~2e-3 超 atol=1e-3 → 81 用例 failed（已知，非新增）。
2. FORCE_BUILD 构建口径（MAMBA/CAUSAL 系列环境变量）。

## 备注

- 复现：`../code/run_tests.sh`（causal-conv1d wheel `--no-deps --target` 注入 + fa-venv torch）。
- 81 failed 明细见完整日志（`causal-conv1d-full` 全量重跑捕获）。