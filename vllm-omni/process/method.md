# vllm-omni 测试方法

> 测试代码见 `../code/run_tests.sh`，结果与日志见 `../results/`、`../logs/`。

## 1. 测什么（算子面）

- 本插件是 **thin adapter**（自有 kernel 为零）——被测面 = 插件链路：平台检测/入口注册 →
  运行时 patch 集生效 → Omni 多阶段管线经 vllm-mars 后端跑通；
- 模型面（历史验证）：Qwen-Image-2.1（t2i/IT2I）、MiniMax-H3-Image（t2i/edit/LoRA）、
  Qwen3-Omni MoE / Qwen3-TTS（deploy YAML）；
- 算子正确性归属底层栈（vllm-mars/hcoplib 条目），本条目只验「桥接是否成立」。

## 2. 怎么测

| 层 | 入口 | 说明 |
|---|---|---|
| 插件探针 | `code/run_tests.sh` 内联 | entry_points 组枚举含 vllm_omni_mars |
| 生成 e2e | 可选层（`OMNI_E2E=1` + `OMNI_MODEL`） | `vllm-omni serve --omni` 后台起服 → 端口等待 → `/v1/images/generations` 一次请求 → 校验 HTTP 200 + b64_json → 杀进程 |

## 3. 判据

- 探针：entry_points 输出含 vllm_omni_mars；
- e2e：HTTP 200 且响应含 `data[0].b64_json`（生成链路通）；延迟/图像质量记录不判定；
- 前置：`HF_HUB_OFFLINE=1` + `USE_HUB_KERNELS=NO`；venv 与模型时代匹配（硬约束）；
- 失败先查时代匹配与 patch 应用日志（`_apply_mars_patches` 逐项 warning），再定性。

## 4. 分类口径（与 torch 模板对应）

| 本项目状态 | torch 模板五类 | 说明 |
|---|---|---|
| pass | 支持 | 探针/e2e 通过 |
| error | 错误 | 起服/请求失败（日志逐条） |
| unsupported | 不支持 | 明确不支持项（如 negative_prompt）单列 |
| skip | 跳过 | 未配置 e2e 层（单列） |
| 已知限制 | —（单列） | USP a2a 后端、TTS graph/SnakeBeta 中和等登记项 |
| poison | 崩溃 | 段错误/卡死（隔离单列） |

## 5. 环境

- 每时代独立 venv（omni030/032/034/035-venv）+ 对应 wheelhouse；host 时代匹配硬约束；
- HPCC 3.10.2.6 + torch 2.13.0+mars + hcoplib `0.4.17+gd534fe3`；Python ≥ 3.12；
- 大模型（MiniMax-H3-Image ~127GB 足迹）单卡需 layer-wise CPU offload（≥135GB 空闲 CPU RAM）。
