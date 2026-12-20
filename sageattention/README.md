# sageattention 测试结论

sageattention（thu-ml/SageAttention 2.0.1 量化注意力）测试记录，**倒序排列（最新测试日期在前）**。
测试方法与环境详见 `process/method.md`；原始数据与汇总见 `results/`；运行日志见 `logs/`。

## 测试状态

| 轮次 | 日期 | 状态 |
|---|---|---|
| 真卡算子测试（本 OPS 轮） | — | **待测**（本轮仅盘点，复现脚本已就绪） |
| 历史验证（移植期，AGENTS.md 记录） | 移植期真卡实测 | **轨 1 53/53（默认）/ 54/54（FP8 强制）；轨 2 厂商 oracle 18/18**（f0542f7 发布态口径；Q 尺度自洽修复后 oracle 有意偏离 1/18，见「已知限制」） |

## 结论（2026-12-20 实测）

**结果**：SageAttention 全测试面 **53/53 passed**（INT8 网格 + FP8 + FP8 强制路径，脚本模式运行）。

**结论**：与历史基线（53/53）一致；INT8-QK+FP16-PV 量化注意力、FP8 量化器 roundtrip（maxerr=0.015）、设备门控行为均验证通过。已知限制（FP8 需新一代硬件门控、varlen 未实现、head_dim=128 仅前向、bf16→fp16 输出）见盘点。详见 `results/2026-12-20/summary.md`；日志 `logs/2026-12-20/`；复现 `code/run_tests.sh`。

---

## 盘点（2026-12-19，未产生测试结论）

> 事实来源：`sageattention-mars` 仓库 `AGENTS.md`（main 分支，2026-12-19 拉取）。

### 1. 项目定位

[thu-ml/SageAttention](https://github.com/thu-ml/SageAttention) **2.0.1**（量化注意力：
QK INT8 量化 + PV FP8/FP16）移植到 Mars GPU（Mars HTHPCC 栈）。路线 = Triton 量化器
（hcTriton）+ 原生重写内核（hctlass cute，64-lane warp 执行模型），**非上游 PTX 内核
直改、非厂商源码**；Python 接口面与厂商参照 wheel 逐模块一致。
Mars 版本标识：`sageattention2.0.1-hpcc3.10.2.6`。

- **对应移植仓库**：`sageattention-mars`

### 2. 算子面盘点

- **Python API**（5 模块，与厂商参照模块面一致）：
  - `sageattn`（主入口：INT8-QK + FP16-PV 量化注意力，GQA/HND/NHD/causal/smooth_k/return_lse）；
  - `sageattn_varlen`（**NotImplementedError**，参照同）；
  - `sageattn_fp8`（FP8 路径，设备门控见「已知限制」1）；
  - FP8 构建设备门控标志（恒真；字面 API 名含架构世代数字，按红线略去，字面名见仓库 AGENTS.md）。
- **原生扩展 `sage_attn_cuda`**（4 绑定）：int8-QK/fp16-PV、int8-QK/fp8-PV、
  fp8-QK/bf16-PV、构建标志；内核为原生重写（kBlockM/N=64、head_dim=128、4 warps、
  FA2 式 online softmax、bottom-right causal 对齐）。
- **Triton 量化器**：`per_block_int8`（BLKQ=128 行组产出 Q 尺度）、hcTriton e4m3 FP8
  量化器（round-trip）。
- **未移植面**（上游多出、参照模块面外）：varlen 内核、per-thread/per-warp 量化粒度、
  INT4、SM90 wgmma/fp8 内核、bwd、fused 内核。

### 3. 测试命令与期望结果

| 项 | 命令 | 期望（历史验证，AGENTS.md） |
|---|---|---|
| 轨 1：vs torch/fp32 参考 | `python tests/test_sageattn.py` | **53/53 PASS**（17 配置；out maxerr ≤1.153e-3 门 5e-3、LSE ≤1e-6 门 2e-3） |
| 轨 1：FP8 强制路径 | `SAGE_ATTN_FORCE_FP8=1 python tests/test_sageattn.py` | **54/54 PASS**（门 3e-2，bf16/fp8-PV 噪声级） |
| 轨 2：厂商 oracle 网格 | `bash tests/run_oracle_grid.sh`（18 配置，需厂商参照环境） | f0542f7 发布态 **18/18 PASS**（out ≤4.9e-4、LSE ≤1e-6）；**Q 尺度自洽修复后有意偏离：1/18 PASS（仅 Sq≤64 对齐）** |
| stderr 门禁 | 上述运行 stderr | 0 字节（零运行时库报错） |

量化内禀误差（信息项）：随机正态输入 vs fp32 精确参考 maxerr ~0.1–0.6（INT8 QK 固有），
与厂商参照同量级。复现脚本：`code/run_tests.sh`。

### 4. 已知限制 / 不支持项

1. **FP8 路径设备门控**：当前 Mars GPU 上 FP8-PV/全 FP8 绑定运行时拒绝（新一代架构
   专属，与厂商参照行为逐字一致）；内核已随包编译，`SAGE_ATTN_FORCE_FP8=1` 可实测
   （emulated 路径，数值语义 = 目标架构硬件 fp8 MMA 的 fp32-累加等价）。
2. **`sageattn_varlen` 未实现**（参照同）。
3. **head_dim=128 固定；仅前向**（无 bwd）；NHD 内部布局（HND 在 Python 边界转置，参照同）。
4. **性能未调优**：smem 48KB/block、无 cp.async/双缓冲、标量 gmem 装载、无 split-KV
   （长序列低并行度）；正确性优先。
5. **bf16 输入经 fp16-PV 路径输出 fp16**（参照同；bf16 原生输出仅全 FP8 路径，该路径
   被设备门控）。
6. **轨 2 oracle 有意偏离**（Q 尺度自洽修复的既定结果，非回归）：修复采上游语义
   （产出=消费=128 行组）后，Sq>64 时输出/LSE 与厂商参照不同（厂商带邻块尺度效应）；
   偏离幅度与双侧参考归因证据见 AGENTS.md §6「修复后复验」。

### 5. 真卡机环境（2026-12-19 现状）

- **`venv-sage`**（被测包测试 venv）/ **`venv-sage-vendor`**（厂商参照 oracle 环境，
  轨 2 用）+ **`sage-wheels/`**（预编译 wheel 目录）。
- 硬件：Mars GPU 真机（HPCC SDK 3.10.2.6，torch 2.13.0+mars，hcTriton 3.6）；
  历史验证口径为单卡（`CUDA_VISIBLE_DEVICES=0`）。
- 运行注意：隔离 venv 经 `PYTHONPATH` 复用主 torch 环境 site-packages；
  `LD_LIBRARY_PATH` 含 SDK `ompi/lib`、`lib64`、`lib`。

### 6. 目录约定

- `code/run_tests.sh`——复现脚本（env 变量口径，无 IP/凭据）；
- `process/method.md`——测试方法简述（算子面、判据、与 torch 模板口径对应）；
- `results/<YYYY-MM-DD>/`、`logs/<YYYY-MM-DD>/`——每轮测试产物（当前为空，仅 `.gitkeep`）。

## 免责声明

本目录内容为 Mars HTHPCC 平台测试记录，按"现状"提供，不作任何明示或默示担保。
问题反馈与联系：labelnet@foxmail.com。
