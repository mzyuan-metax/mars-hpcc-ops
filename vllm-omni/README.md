# vllm-omni 测试结论与盘点

vllm-omni（vllm-omni 多模态插件 → Mars HTHPCC 适配插件）测试记录。结论**倒序排列（最新测试日期在前）**；
本轮先完成盘点，真卡测试结论以「待测」占位。
测试方法见 `process/method.md`；复现脚本见 `code/run_tests.sh`；原始数据见 `results/`、日志见 `logs/`。

## 盘点（2026-12-19）

**项目定位**：vllm-omni 多模态插件的 Mars 适配插件（thin adapter）——不修改 vllm-omni/vllm-mars
源码、不 override `vllm.platform_plugins`、不 monkey-patch vllm-mars 注册，仅以
`vllm_omni.platform_plugins` 入口插件把 Omni 执行栈（多阶段多模态管线）桥接到 mars 运行时。
**对应移植仓库**：vllm-omni-mars。**AGENTS 缺失**（仓库根无 AGENTS.md；
本盘点事实来源 = 仓库 README + `src/vllm_omni_mars/plugin.py`）。

### 算子面盘点（来源：仓库 README / plugin.py）

| 面 | 内容 |
|---|---|
| 插件面（非算子库，自有 kernel 为零） | `platform.py`（mars Omni 平台检测/能力探针）、`plugin.py`（入口编排 `_apply_mars_patches`，逐 patch 独立应用、单点失败不阻塞其余）、`worker/`（mars worker hooks） |
| 运行时 patch 集 | deploy resolution、code_predictor、import_utils、cuDNN 兼容、Qwen3-Omni thinker capture、Qwen3-TTS guards（Code2Wav cudagraph / Triton SnakeBeta 默认中和）、Wan sync、MiniMax-H3 sync、joy_image、SDPA mask clamp、rank-safe transformers KV cache 等（有序清单见 `plugin.py`；原样保留约定） |
| 部署面 | `deploy/` 各 stage 部署 YAML（qwen3_omni_moe、qwen3_tts 等）；`joy_image/` vendored JoyAI-Image-Edit 管线（上游移除后的唯一供应方） |
| 模型面（历史验证） | Qwen-Image-2.1（t2i/IT2I；单卡 / 双卡 `--cfg-parallel-size 2`）、MiniMax-H3-Image（t2i/edit/LoRA；单卡 layer offload / 双卡 Ulysses SP）、Qwen3-Omni MoE / Qwen3-TTS（deploy YAML） |
| 量化 | 自有零量化 kernel：Omni LLM stage 走 vllm-mars（FP8/INT8 等）；扩散图像模型 BF16（上游未资质化扩散量化） |

### 测试命令与期望结果（已有验证数据）

| 层 | 入口 | 期望结果（历史验证） |
|---|---|---|
| 插件探针 | `python -c "from importlib.metadata import entry_points; print(entry_points(group='vllm_omni.platform_plugins'))"` | vllm_omni_mars 入口在列 |
| t2i e2e | `vllm-omni serve <model> --omni --port <p>` → `curl /v1/images/generations` | HTTP 200 + b64_json PNG（Qwen-Image-2.1 单卡 ~26s@1024²；MiniMax-H3 ~11s@1024²，layer offload 峰值 GPU ~8GB） |
| IT2I/edit | `curl /v1/images/edits`（或 `examples/edit.py`） | HTTP 200 + 编辑结果（Qwen-Image ~28s；MiniMax-H3 4096² ~50MB） |
| 离线前置 | `HF_HUB_OFFLINE=1`；`USE_HUB_KERNELS=NO` | 必须（transformers 5.x hub-kernel 离线获取在 mars 上崩溃） |

### 已知限制 / 不支持项（来源：仓库 README，4 项）

1. **host 时代匹配硬约束**：vllm / vllm-mars / vllm-omni / 插件须同一 release train
   （0.30/0.32/0.34/0.35 线各配独立 venv + 对应 wheelhouse）。
2. MiniMax-H3：`negative_prompt` 不支持；请求契约 omit `num_inference_steps`（默认 6）与
   `guidance_scale`（默认 1）；单请求单图；<2048² 尺寸在 ≥2048² 画布渲染后缩回。
3. 双卡 Ulysses SP 必须 `--ulysses-a2a-backend nccl`（默认 copy_engine 直调 CUDA 运行时 API
   `cudaMemcpy2D/3DAsync` + CUDA symmetric memory，mars 上失败；nccl 映射 HCCL）；
   2 卡硬件单图延迟单卡 layer offload 更快（~11s vs ~37s），USP 收益在扩展性/并发或单卡装不下时。
4. Qwen3-TTS Code2Wav 内层 CUDA graph 默认中和为 no-op；Triton SnakeBeta kernel 默认强制 eager
   （`VLLM_OMNI_MARS_ENABLE_*` 环境变量可保留）。

### 真卡机环境

- `~/omni030-venv` / `~/omni032-venv` / `~/omni034-venv` / `~/omni035-venv`（每时代一个，
  host 时代匹配硬约束）+ `omni0xx-wheelhouse`（对应时代 wheel 物料）；
- 全线条验证环境：HPCC 3.10.2.6 + torch 2.13.0+mars + hcoplib `0.4.17+gd534fe3`；
  Python ≥ 3.12；2×64 GB Mars GPU。

### 测试状态

- **已有历史验证**：插件探针 + 生成循环 e2e（Qwen-Image-2.1 / MiniMax-H3-Image，数据见上）。
- **待测**：本仓复测——按目标时代选 venv，运行 `code/run_tests.sh`
  （env：`VENV`/`OMNI_E2E`/`OMNI_MODEL`/`HPCC_PATH`/`OUTDIR`），
  结果按日期落 `results/<YYYY-MM-DD>/`、日志落 `logs/<YYYY-MM-DD>/`。
