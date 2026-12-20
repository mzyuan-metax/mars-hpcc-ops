# vLLM 测试结论与盘点

vLLM（vLLM → Mars HTHPCC mars 平台插件）测试记录。结论**倒序排列（最新测试日期在前）**；
本轮先完成盘点，真卡测试结论以「待测」占位。
测试方法见 `process/method.md`；复现脚本见 `code/run_tests.sh`；原始数据见 `results/`、日志见 `logs/`。

## 盘点（2026-12-19）

**项目定位**：vLLM 硬件插件（mars 平台）——让 vLLM 运行于 Mars GPU：CUDA-like 后端，
经 cu-bridge 工具链（`nvcc`/`gnu`→`cucc`→`htcc`）提供近原生 CUDA 体验；按 vLLM 插件 RFC
（hardware pluggable / plugin 架构增强）实现。
**对应移植仓库**：vLLM-mars（当前发布线 `v0.35.0-dev` 对齐 vLLM v0.35.0；
wheel `vllm_mars-0.35.0+hpcc3.10.2.6.torch2.13.0-cp312`；另 0.30/0.32/0.33/0.34 历史线）。
注：仓库根 AGENTS.md 为 `.agents/` 工作流发现入口（贡献/评审/升级工作流），
算子面与验证口径来源 = 仓库 README。

### 算子面盘点（来源：仓库 README）

| 面 | 内容 |
|---|---|
| 推理算子栈 | **hcoplib**（`_C`/`_moe_C` kernel，生产口径）+ hctlassEx kernel；树内 `csrc/` 原生扩展经 cu-bridge 构建（`USE_PRECOMPILED_KERNEL=0` 为内核开发模式；生产必须 hcoplib） |
| fused_moe oracle 量化后端 | FP8（weight-only-A 路径 `VLLM_MARS_USE_FP8_WO_A`）/ INT8（per-token INT8 激活，masked MoE）/ INT4（W4A16）/ MXFP4 / 未量化（BF16/FP16）；量化 kernel 全部由 hcoplib 提供 |
| 模型执行层 | `vllm_mars/model_executor/`（kernels/layers，含 fused_moe oracle 量化后端选择）、`vllm_mars/models/`（模型适配）、`vllm_mars/patch/`（运行时 monkey-patch：bugfix/enhancement/models，`patch/AUDIT.md` 审计） |
| 平台层 | `vllm_mars/platform.py`（平台注册/设备探测/能力探针）、distributed/device_allocator/v1/registry/utils |

### 测试命令与期望结果（已有验证数据）

| 层 | 入口 | 期望结果（历史验证） |
|---|---|---|
| import 探针 | `python -c "import vllm, vllm_mars; print(vllm.__version__, vllm_mars.__version__)"` + 12 步探针（S0–S11：平台检测 + 全 import 链，断言 Hpcc 平台被报告、entrypoints 可加载） | 通过（每条发布线真卡检查） |
| 生成 e2e | `vllm serve <model> --load-format dummy`（真卡 TP=2）：tokenize→attention/MoE→sampling→detokenize | v0.34.0 线：探针 + 生成 e2e 真卡验证；v0.35.0 线：Qwen4-35B-A3B 合成 4 层 dummy e2e + 真 tokenizer 全链验证 |
| 模型级回归 | 按线按需：量化精度 / MoE 路径 / 投机解码等 | —（逐线记录） |

**构建口径**：vLLM host 源码构建 `VLLM_TARGET_DEVICE=empty`
（`python tools/use_existing_torch.py` + `VLLM_TARGET_DEVICE=empty pip install . --no-build-isolation --no-deps`；
**不得**从 PYPI 装 vllm）；插件 `pip install . --no-build-isolation`（或 `setup.py bdist_wheel`）。

### 已知限制 / 不支持项（来源：仓库 README，3 项）

1. vLLM 0.35.0 host 尚不提供 `tokenizer_mode="qwen4"`（原生 Qwen4 segment chat encoder）；
   真 checkpoint serving 需 Qwen4 tiktoken tokenizer 资产与模型权重。
2. 生产必须使用 hcoplib 预编译 kernel（`USE_PRECOMPILED_KERNEL=1`）；树内 csrc 仅内核开发用
   （build 与 runtime 的 `USE_PRECOMPILED_KERNEL` 须一致；CUDA-only 构建设定不适用 hpcc）。
3. 禁止从 PYPI 安装 vllm：CUDA 构建携带的依赖/kernel 会在 hpcc 后端误触发运行时错误。

### 真卡机环境

- **无专属 venv**（待确认/构建）；参考口径：Python 3.12 + torch 2.13.0+mars + HPCC SDK 3.10.2.6 +
  匹配版本 hcoplib wheel（如 `hcoplib-0.4.17+hpcc3.10.2.6.torch2.13-cp312`）；
  仓库 `env.sh` 提供 HPCC_PATH/cu-bridge/PATH/LD_LIBRARY_PATH；
- Mars GPU 双卡真机（e2e 用 TP=2）。

### 测试状态

- **已有历史验证**：import 探针 + 生成 e2e（0.30.0/0.32.0/0.34.0/0.35.0 线，数据见上）。
- **待测**：本仓复测——先确认/构建专属 venv，再运行 `code/run_tests.sh`
  （env：`VENV`/`HPCC_PATH`/`OUTDIR`；e2e 层另需 `E2E=1`/`VLLM_MODEL`），
  结果按日期落 `results/<YYYY-MM-DD>/`、日志落 `logs/<YYYY-MM-DD>/`。

---

## 结论（2026-12-20 实测）

**结果**：vllm-0.35.0+empty + vllm_mars-0.35.0 `--target` 注入后**基础导入探针 PASS**（torch 2.13.1-hpcc3.10.2.6 / cuda avail True / vllm 0.35.0 / vllm_mars import OK）。

**结论**：Mars 平台 vLLM 0.35.0 底座（empty 构建口径 + vllm_mars 适配层）导入正常，torch.cuda 可用。LLM 入口需补传递依赖（cloudpickle 等）；生成 e2e 需真实模型权重（e2e-model-qwen/qwen4moe 当前仅配置+tokenizer，无 safetensors）。S0–S11 完整探针与生成 e2e 历史已验证。详见 `results/2026-12-20/summary.md`；日志 `logs/2026-12-20/`；复现 `code/run_tests.sh`。
