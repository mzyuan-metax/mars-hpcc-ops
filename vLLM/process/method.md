# vLLM 测试方法

> 测试代码见 `../code/run_tests.sh`，结果与日志见 `../results/`、`../logs/`。

## 1. 测什么（算子面）

- vLLM 是**推理 serving 栈**，无 torch 式单算子覆盖口径；验证分层：
  ① import 探针（平台检测 + 全 import 链）② 生成 e2e（tokenize→attention/MoE→sampling→detokenize）
  ③ 模型级回归（量化精度/MoE/投机解码，按线）；
- 算子实体由 hcoplib（`_C`/`_moe_C`）与 hctlassEx 提供——本项目口径是「栈可用性」，
  算子级正确性归属 hcoplib 条目。

## 2. 怎么测

| 层 | 入口 | 说明 |
|---|---|---|
| import 探针 | `code/run_tests.sh` 内联 | `import vllm, vllm_mars` + 版本打印（仓库 tools/ 有 12 步探针 S0–S11 可加跑） |
| 生成 e2e | 可选层（`E2E=1` + `VLLM_MODEL`） | `vllm serve --load-format dummy` 后台起服 → 健康等待 → 一次 completions 请求 → 杀进程 |

## 3. 判据

- 探针：rc=0 且版本行输出；
- e2e：HTTP 200 + 非空生成内容（dummy 权重只验链路，不验数值质量）；
- 起服失败先核对：host 为 `VLLM_TARGET_DEVICE=empty` 源码构建、hcoplib 版本匹配、
  `USE_PRECOMPILED_KERNEL` build/runtime 一致——再定性。

## 4. 分类口径（与 torch 模板对应）

| 本项目状态 | torch 模板五类 | 说明 |
|---|---|---|
| pass | 支持 | 探针/e2e 通过 |
| error | 错误 | 起服/请求失败（日志逐条） |
| unsupported | 不支持 | 干净 not-implemented/未注册能力（如缺失的 tokenizer_mode） |
| skip | 跳过 | 未配置 e2e 层（单列） |
| poison | 崩溃 | 段错误/卡死/驱动争用不自愈（隔离单列） |

## 5. 环境

- 真卡机当前**无专属 venv**（待确认/构建）；口径：Python 3.12 + torch 2.13.0+mars +
  HPCC SDK 3.10.2.6 + 匹配 hcoplib；`env.sh` 统一导出 HPCC_PATH/cu-bridge/PATH/LD_LIBRARY_PATH；
- 安装前清理 checkout 内旧构建产物（build/dist/*.egg-info 等，逐路径确认后再删）。
