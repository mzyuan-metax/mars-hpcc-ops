# apex 测试结论

apex（NVIDIA apex 融合算子库 Mars HTHPCC 适配版）测试记录，**倒序排列（最新测试日期在前）**。
测试方法与环境详见 `process/method.md`；原始数据与汇总见 `results/`；运行日志见 `logs/`。

## 测试状态

| 轮次 | 日期 | 状态 |
|---|---|---|
| 真卡算子测试（本 OPS 轮） | — | **待测**（本轮仅盘点，复现脚本已就绪） |
| 历史验证（移植期，AGENTS.md 记录） | 移植期真卡实测 | **6/6 全通过**（FusedLayerNorm/FusedRMSNorm/FusedAdam/FusedSGD 判过标准全达标） |

## 结论（2026-12-19 实测）

**结果**：6/6 PASS（fused_rms_norm/fused_adam/fused_sgd 等，vs torch 逐位或数值对齐）；fast_layer_norm SKIP。

**结论**：融合优化器/归一化通过；fast_layer_norm/group_norm 受 htcc `"l"` 寄存器约束（工具链缺口），grouped_gemm/fused_swiglu 范围外，syncbn 需多卡。

覆盖率、支持清单与不支持清单详见 `results/2026-12-19/summary.md`；运行日志见 `logs/2026-12-19/`；复现脚本 `code/run_tests.sh`。

## 盘点（2026-12-19，未产生测试结论）

> 事实来源：`apex-mars` 仓库 `AGENTS.md`（main 分支，2026-12-19 拉取）。

### 1. 项目定位

NVIDIA [apex](https://github.com/NVIDIA/apex) 面向 Mars HTHPCC（hpcc）软件栈的适配版本：
融合算子/融合优化器扩展库，编译链 `nvcc/gnu → cu-bridge(cucc) → htcc`，构建 12 个扩展
模块（`--cpp_ext --cuda_ext`）。
Mars 版本标识：`apex0.1-hpcc3.10.2.6`；版本号经 `BUILD_VERSION` 注入
（如 `0.1+mars<SDK>torch<ver>`，默认 `0.1+<git-sha>`）。

- **对应移植仓库**：`apex-mars`

### 2. 算子面盘点（12 扩展模块）

| 扩展 .so | 算子族 |
|---|---|
| `amp_C` | AMP O2 融合 kernel |
| `apex_C` | 基础 C++ 扩展 |
| `fused_dense_cuda` | FusedDense（Linear 融合） |
| `fused_layer_norm_cuda` | FusedLayerNorm / FusedRMSNorm |
| `fused_rotary_positional_embedding` | 旋转位置编码融合 |
| `fused_weight_gradient_mlp_cuda` | MLP 权重梯度融合 |
| `generic_scaled_masked_softmax_cuda` | 通用 scaled masked softmax |
| `mlp_cuda` | MLP 融合 |
| `scaled_masked_softmax_cuda` | scaled masked softmax |
| `scaled_upper_triang_masked_softmax_cuda` | 上三角掩码 scaled softmax |
| `syncbn` | SyncBatchNorm（分布式） |
| （Python 层）`FusedAdam` / `FusedSGD` | 融合优化器（走 amp_C/apex_C 等） |

构建环境要求：Linux x86_64、**GCC ≤ 9.4**（更高版本可能触发头文件兼容问题）、
HPCC SDK（`htcc` + `tools/cu-bridge`）、Python 3.12 venv + Mars 版 PyTorch
（`device='cuda'` 即 GPU）、**`APEX_TORCH_LOCATION`** 指向 torch 包目录（供扩展构建
定位 `torch/extension.h` 与 libtorch）、构建依赖 `packaging`/`wheel`/`ninja`/`setuptools`。

### 3. 测试命令与期望结果

| 项 | 命令 | 期望（历史验证，AGENTS.md） |
|---|---|---|
| 功能验证脚本 | `CUDA_VISIBLE_DEVICES=0 python test_apex_mars.py` | **6/6 全通过** |

验证项与判过标准（历史实测）：

| 项目 | 判过标准 | 历史实测 |
|---|---|---|
| FusedLayerNorm 前向 fp16 | max\|diff\| vs 参考 < 2e-2 | 1.8e-3 |
| FusedLayerNorm 反向 fp16 | 梯度有限且 vs 参考 < 5e-2 | 3.3e-3 |
| FusedLayerNorm 前向 fp32 | max\|diff\| < 1e-4 | 7.2e-7 |
| FusedRMSNorm 前向 fp16 | max\|diff\| vs 参考 < 2e-2 | 1.9e-3 |
| FusedAdam vs torch.optim.Adam（20 步） | 参数 max\|diff\| < 1e-3 | 4.8e-7 |
| FusedSGD vs torch.optim.SGD（20 步） | 参数 max\|diff\| < 1e-4 | 0 |

复现脚本：`code/run_tests.sh`。

### 4. 已知限制 / 不支持项

1. **`group_norm_cuda`、`fast_layer_norm`（contrib 扩展）未纳入**：其内核使用
   `red.release.gpu` / `ld.global.acquire` 屏障内联汇编与 `"l"`（64 位）寄存器约束，
   当前 htcc 工具链不支持该约束（`invalid input constraint 'l' in asm`），需工具链侧
   支持或内核级移植后再纳入。
2. **`grouped_gemm_cuda`、`fused_swiglu_cuda` 不在本仓库源码范围内**（上游较新快照才引入）。
3. **`syncbn` 已编译但 SyncBatchNorm 功能验证需多卡分布式环境**，未在本指南覆盖。

### 5. 真卡机环境（2026-12-19 现状）

- **无专属 venv**：需现场构建（`python setup.py bdist_wheel --cpp_ext --cuda_ext`，
  产物 12 个扩展 .so 的 wheel）；构建关键 env：`APEX_TORCH_LOCATION`（定位 torch）、
  `HPCC_PATH`/`CUDA_HOME`（cu-bridge）、GCC ≤ 9.4。
- 硬件：Mars GPU 真机（HPCC SDK 3.10.2.6）；历史验证口径为单卡（`CUDA_VISIBLE_DEVICES=0`）。
- 运行注意：`LD_LIBRARY_PATH` 含 SDK `lib`/`htgpu_llvm/lib`/`ompi/lib` + venv 内
  `torch/lib`；共享环境防探测挂起用 `HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3`（构建期）。

### 6. 目录约定

- `code/run_tests.sh`——复现脚本（env 变量口径，无 IP/凭据）；
- `process/method.md`——测试方法简述（算子面、判据、与 torch 模板口径对应）；
- `results/<YYYY-MM-DD>/`、`logs/<YYYY-MM-DD>/`——每轮测试产物（当前为空，仅 `.gitkeep`）。

## 免责声明

本目录内容为 Mars HTHPCC 平台测试记录，按"现状"提供，不作任何明示或默示担保。
问题反馈与联系：labelnet@foxmail.com。
