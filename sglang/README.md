# sglang 测试结论与盘点

sglang（sgl-project/sglang → Mars HTHPCC）测试记录。结论**倒序排列（最新测试日期在前）**；
本轮先完成盘点，真卡测试结论以「待测」占位。
测试方法见 `process/method.md`；复现脚本见 `code/run_tests.sh`；原始数据见 `results/`、日志见 `logs/`。

## 盘点（2026-12-19）

**项目定位**：sgl-project/sglang **官方 v1.0.0 源码**（非厂商分支）适配 Mars HTHPCC 栈——
上游 serving 栈大体设备无关，经 hpcc torch 构建的 CUDA 兼容面运行；适配集中在
JIT-CUDA/htcc 兼容、低 shared-memory attention kernel、Qwen4 checkpoint 映射与离线依赖版本。
**对应移植仓库**：sglang-mars（Mars 版本 `sglang1.0.0-hpcc3.10.2.6`）。

### 算子面盘点（来源：AGENTS.md）

| 面 | 内容 |
|---|---|
| JIT CUDA/htcc kernel | activation、moe route（route_warp）、sampling softmax、QSA indexer 等；cu-bridge `nvcc`→`cucc`→htcc（`CUDA_HOME` 指向 cu-bridge）；htcc 缺失特性经 `__HPCC__` 软件回退/路径重定向（`is_hpcc_runtime()`、`-D__grid_constant__=`、`-lruntime_cu` 替代 libcudart、libdevice 符号回退标准设备数学函数） |
| Triton attention 面 | extend/decode attention（64 KB shared memory tile 收缩分支）、QSA 稀疏 GQA prefill（block_n ≤32、num_stages=1）、GDN chunked 递归（`SGLANG_GDN_CHUNK_H_NUM_STAGES=1`） |
| sgl_kernel | 由 **hcoplib** 供包（`torch.ops.sgl_kernel.*` 命名空间；纯 Python 薄包前置；gemma_rmsnorm 等由 torch 提供） |
| 模型适配 | Qwen4-MoE checkpoint 映射 → Qwen4-Exp 实现（+MTP）；JIT act-and-mul kernel 在 hpcc 路由到 hcoplib sgl_kernel |
| 依赖版本（离线闭包） | transformers==5.19.0、tokenizers==0.23.2、xgrammar==0.2.7、blake3>=1.0.0 等 |

### 测试命令与期望结果（已有验证数据）

| 测试 | 入口 | 期望结果（历史验证） |
|---|---|---|
| 依赖链 | 依赖安装 / `import sglang` / http_server / launch / model load | PASS |
| `/generate` | `python -m sglang.launch_server --model <m> ...` → POST `/generate` | Qwen3.5-4B（hybrid GDN，bf16，tp=1）PASS——连贯、temp 0 确定性 |
| `/v1/chat/completions` | 同上 | Qwen3.5-4B PASS；Qwen4-35B-A3B（MoE 256 experts + GDN + QSA，bf16，106 GB，tp=2）PASS——连贯、事实正确 |
| triton 交叉验证 | triton-mars 3.6 功能套件（elementwise/row 归约/`tl.dot`/softmax/atomics/num_warps matmul） | max diff 0.0（非争用 GPU） |

**必需运行时设置**（环境/集成问题，非 kernel 缺陷）：`--image-processor-backend pil`；
`--disable-decode-cuda-graph --disable-prefill-cuda-graph`（1.0 移除 `--disable-cuda-graph`）；
venv `bin` 在 PATH（triton JIT 调 ninja）；`SGLANG_IS_FLASHINFER_AVAILABLE=false`；
`SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1`；`SGLANG_GDN_CHUNK_H_NUM_STAGES=1`；`CUDA_HOME`=cu-bridge。

### 已知限制 / 不支持项（来源：AGENTS.md，5 项）

1. 目标每 block 仅 64 KB shared memory（sm80 级参照为 160 KB+）：attention tile 收缩/流水级缩减
   （hpcc-gated 分支：extend/decode/QSA/GDN）。
2. flashinfer 禁用：hpcc flashinfer（0.2.6）早于 sglang 1.0 急切 import 的 API（NVFP4/MXFP4 量化、
   `comm.mnnvl` 等）；相关路径路由到 Triton/torch；flashinfer attention 后端不使用（显式选 triton）。
3. 少量 JIT CUDA helper（如 `utils.cuh` 部分 lane-id 路径）htcc 下编译失败 → 回退 Triton/torch
   实现（非致命；Qwen3.5-4B 生成仍正确）。
4. 1.0 CLI 变更：`--disable-cuda-graph`、`--disable-fast-image-processor` 已移除（新旗标替代）。
5. JIT act-and-mul kernel 依赖 `%%laneid` warp PTX 与 32-thread warp 模型（目标 64-thread warp）→
   `_jit_act_supported` 在 hpcc 返回 False（activation 路由 hcoplib sgl_kernel）。

### 真卡机环境

- `~/sglang-venv`：测试 venv（Python 3.12；torch 2.13.0+mars；离线 wheelhouse 安装，
  `SETUPTOOLS_SCM_PRETEND_VERSION=1.0.0+mars3.10.2.6`、`SGLANG_BUILD_RUST_EXTS=none`、
  `--no-build-isolation --no-deps`）；
- HPCC SDK 3.10.2.6：`HPCC_PATH`；`LD_LIBRARY_PATH` 含 ompi/lib + torch/lib；`CUDA_HOME`=cu-bridge；
  Mars GPU 双卡（Qwen4-35B-A3B 用 tp=2）。

### 测试状态

- **已有历史验证**：两模型 e2e（`/generate` + `/v1/chat/completions`）PASS（数据见上）。
- **待测**：本仓复测——运行 `code/run_tests.sh`（env：`VENV`/`SGLANG_SRC`/`HPCC_PATH`/`OUTDIR`；
  e2e 层需 `SGLANG_E2E=1`/`SGLANG_MODEL`/`TP`），
  结果按日期落 `results/<YYYY-MM-DD>/`、日志落 `logs/<YYYY-MM-DD>/`。

附注（运维）：pkill/pgrep 匹配含 `sglang` 的模式会误伤操作员自己的 SSH shell——用括号技巧
（`launch_[s]erver`）或按显式 PID kill。
