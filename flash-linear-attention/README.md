# flash-linear-attention 测试结论与盘点

flash-linear-attention（fla 线性注意力库 → Mars HTHPCC）测试记录。结论**倒序排列
（最新测试日期在前）**；本轮先完成盘点，真卡测试结论以「待测」占位。
测试方法见 `process/method.md`；复现脚本见 `code/run_tests.sh`；原始数据见
`results/`、日志见 `logs/`。

## 盘点（2026-12-19）

**项目定位**：fla-org/flash-linear-attention 0.5.0（MIT）的 Mars HTHPCC 源码移植树
——纯 Python + Triton 包（hcTriton JIT，无 CUDA C++/native extension），Python/Triton
面与厂商 wheel 逐文件对齐（372 个 .py 全量）；厂商 native 扩展 `fla_hpcc`（4 个 GDN
chunk 加速函数，无源码）缺失 → 全 Triton 路径，功能等价、GDN 性能面降级。
**对应移植仓库**：flash-linear-attention-mars（tag v0.5.0）。

### 算子面盘点（来源：AGENTS.md）

| 面 | 内容 |
|---|---|
| ops 全库（372 .py） | GDN/gated_delta_rule（chunk + fused_recurrent + fi_chunk_gated_delta_rule varlen）、simple_gla、linear_attn、delta_rule、kda（chunk + fused_recurrent）、comba、rwkv7、generalized_delta_rule/dplr、cp（context parallel）、nsa/moba/path_attn/titans/ttt 等算子族 |
| modules | activations（sigmoid/swish/swiglu）、rotary、token_shift、grpo、fused_bitlinear、layernorm（RMSNorm/LayerNorm）等 |
| models/layers | transformers 集成（GDN 模型 modeling、FLALayer/FLACache 等） |
| native 扩展 | 厂商 `fla_hpcc` 4 函数（chunk_fwd_o/chunk_gated_delta_rule_fwd_h/_bwd_dhu/_fwd_kkt_solve）**本树不含**；`is_hpcc_kernel_capable()` 门控恒走 Triton 回退 |

### 测试命令与期望结果（已有验证数据，2026-12-19）

| 测试 | 入口 | 期望结果（历史验证数据） |
|---|---|---|
| 厂商 oracle 对比 | `tests/mars/oracle_dump.py --suite all` + `oracle_compare.py`（本树 vs `~/venv-fla-vendor`） | 9 族用例 PASS（gdn chunk/recurrent、fi varlen、simple_gla、delta_rule、linear_attn、kda recurrent 等）；判据 max_abs ≤5e-2 且 err_ratio ≤1e-2；bf16 GDN chunk K=128 本树 Triton vs 厂商 native max_abs=1.22e-4（噪声级）；多数用例逐位一致 |
| GDN 梯度检查 | `tests/mars/grad_check_gdn.py bf16 fp16` | bf16/fp16 o/dq/dk/dv err_ratio ≤5.1e-3，PASS |
| bf16 广谱探针 | `tests/mars/probe_bwd_sweep.py` | 7/8 通过；唯一缺口 chunk_kda 反向（hcTriton MLIR→LLVM 转换缺口，本树不可绕） |
| 上游 pytest 子集 | `tests/ops/test_gated_delta.py` + `test_solve_tril.py` + `test_utils.py` | **122/122 通过**（vs naive fp32 参考，33.57s） |
| 模型级 E2E | `tests/models/test_modeling_gated_deltanet.py` | **3/3 通过**（170.92s：定长+varlen 前向一致性 diff=0、反向、generation KV cache 增量解码） |

### 已知限制 / 不支持项（来源：AGENTS.md，6 项）

1. 厂商 native GDN 加速扩展（`fla_hpcc`）缺失：Triton 回退保功能，但 bf16 GDN
   chunk K=128/256 shape 峰值性能低于厂商 native 路径。
2. hcTriton 工具链缺口（上游栈问题）：bf16 tile 归约 lowering 缺口（dqkwg 已绕，
   fp32 提升）；`hpcc.shfl.sync` 未注册（KDA chunk intra 受阻，GDN chunk 全系不受影响）。
3. torch.compile 不可用（栈限制；常规路径不依赖）；`FLA_USE_CUDA_GRAPH` 未验证，默认关闭。
4. transformers 版本面：验证环境 5.22.2；4.x 兼容面未验证。
5. 未覆盖面：`ops/cp/`（多卡）、`modules/conv/` cp/cuda 子路径（依赖外部
   causal-conv1d）、tilelang backend 路径、nsa/moba/path_attn/titans/ttt 算子族真卡验证未展开。
6. 上游全量测试矩阵（40+ 算子族 × 多 shape）未全跑；已验证面覆盖厂商 wheel 目标功能面。

### 真卡机环境

- `~/venv-fla`：本树 wheel 测试 venv（`--system-site-packages` + `.pth` 桥接 fa-venv；
  另装 transformers 栈 wheel——模型层 import 链需要）；
- `~/venv-fla-vendor`：厂商 wheel 参照 venv（只读，oracle 对比用）；
- `~/fla-wheels`：本树 wheel（`flash_linear_attention-0.5.0+mars<SDK>torch<torch>-cp312-...whl`）。

### 测试状态

- **已有历史验证**：oracle 9 族 + 梯度检查 + 探针 7/8 + pytest 122/122 + 模型 E2E 3/3
  （2026-12-19，数据见上；stderr 零 HCR 报错扫描通过）。
- **待测**：阶段 2 真卡复测——运行 `code/run_tests.sh`，结果按日期落
  `results/<YYYY-MM-DD>/`、日志落 `logs/<YYYY-MM-DD>/`。

## 结论（2026-12-20 实测）

| 日期 | 测试对象 | 结果 | 结论 |
|---|---|---|---|
| 2026-12-20 | flash-linear-attention-mars（venv-fla，`pytest tests/modules/`） | **373 passed / 67 failed / 4 skipped**（≈84.8%） | 主体可用；67 失败中 **56 为 hcTriton `invalid configuration argument` 后端限制**（非 fla 缺陷）+ ~11 数值断言。详见 `results/2026-12-20/summary.md` |