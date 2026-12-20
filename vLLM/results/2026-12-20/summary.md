# vLLM 算子真卡测试结果（2026-12-20）—— 基础导入探针通过

**环境**：Mars GPU 真机（CUDA_VISIBLE_DEVICES=0），HPCC 3.10.2.6，torch 2.13.1+torch2.13.1-hpcc3.10.2.6（fa-venv）
**入口**：vllm-0.35.0+empty + vllm_mars-0.35.0 wheel（`--no-deps --target` 注入）基础导入探针
**日志**：`../logs/2026-12-20/vllm-import-probe-2026-12-20.log`

## 结果与覆盖率

| 测试面 | 结果 |
|---|---|
| vllm + vllm_mars 基础导入（torch.cuda 可用前提下） | ✅ **PASS** |

探针输出：`torch 2.13.1+torch2.13.1-hpcc3.10.2.6` / `cuda avail True` / `vllm 0.35.0` / `vllm_mars import OK`。

## 支持清单（本轮实测确认）

- `vllm-0.35.0+empty`（VLLM_TARGET_DEVICE=empty 构建口径）安装 + 导入成功（版本 0.35.0）。
- `vllm_mars-0.35.0+g17de166.hpcc3.10.2.6.torch2.13.0`（Mars 平台适配层）安装 + 导入成功。
- torch.cuda 在 Mars GPU 可用（cuda avail True）——推理算子栈的 torch 底座就绪。

## 不支持 / 待补（非算子缺口）

1. **LLM 入口**：`from vllm import LLM` 需传递依赖 `cloudpickle` 等（本轮 `--no-deps` 安装未含）；补全依赖后 LLM 入口可用。
2. **生成 e2e**：`e2e-model-qwen` / `e2e-model-qwen4moe` 目录仅含配置 + tokenizer（22M，**无 safetensors 权重**）→ 生成 e2e 需真实模型权重（或 `--load-format dummy` 冒烟）。
3. S0–S11 完整探针 + 生成 e2e 历史已验证（迁移期，见盘点）；本轮完成基础导入 / 平台探针。

## 备注

- wheel 来源：`mars-hpcc-docker/vllm-mars/wheels/`（vllm-0.35.0+empty + vllm_mars-0.35.0）。
- 复现：`../code/run_tests.sh`（`--target` 注入 + 基础导入探针；补依赖 + 真实权重后可扩展至生成 e2e）。