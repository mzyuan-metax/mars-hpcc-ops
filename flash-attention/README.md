# flash-attention 测试结论与盘点

flash-attention（FlashAttention-2 → Mars HTHPCC）测试记录。结论**倒序排列（最新测试日期在前）**；
本轮先完成盘点，真卡测试结论以「待测」占位。
测试方法见 `process/method.md`；复现脚本见 `code/run_tests.sh`；原始数据见 `results/`、日志见 `logs/`。

## 盘点（2026-12-19）

**项目定位**：高效精确注意力库 FlashAttention-2（内部版本 2.6.3）的 Mars HTHPCC 移植——
边界感知命名迁移 + 442 个预生成 GPU kernel + 按包构建脚本对齐（非重写）。
**对应移植仓库**：flash-attention-mars（`main` 基线 + `2.25.2` 版本分支）。

### 算子面盘点（来源：AGENTS.md）

| 算子面 | 内容 |
|---|---|
| 主包 `flash_attn`（`flash_attn_2_cuda` 扩展） | `flash_attn_func` / `flash_attn_varlen_func`：前向（non-causal/causal）、反向梯度、MQA/GQA、fp16/bf16、head dim ≤256；fp8 输入被运行时门控拒绝 |
| 预生成 kernel | 442 个重型 CUTLASS kernel（fwd/bwd，hdim 最高 256，两种 Mars GPU 架构目录） |
| 子包 `fused_dense_lib` | `linear_act_forward`（relu/gelu ± bias 融合）、`bias_act_linear_dgrad_bgrad`（wgrad/dgrad/bgrad） |
| 子包 `xentropy_cuda_lib` | xentropy 前向（loss）/ `max_log_sum_exp` / 反向 |
| 子包 `dropout_layer_norm` | fused dropout + layer norm 前向（±residual）/ 反向（dx0、dgamma、dbeta） |
| 子包 `rotary_emb` | `apply_rotary` 前向/反向（conj） |

### 测试命令与期望结果（已有验证数据）

| 测试 | 入口 | 期望结果（历史验证数据） |
|---|---|---|
| 四子包 | `python tools/test_fa_subs.py [子包 ...]`（缺省跑全部） | **50/50 通过**（fp16/bf16/fp32 vs torch 参考）；判例：rotary fp16 max\|diff\|≈1.6e-3、xentropy fp32 loss≈1.9e-6、dropout_layer_norm fp16 fwd≈1.9e-3、fused_dense wgrad≈2.6e-4 |
| 主包功能 | 真卡前向（non-causal/causal）、反向梯度 vs 参考 `softmax(QKᵀ/√d)V` | 通过（fp16 max\|diff\|≈5e-4） |

### 已知限制 / 不支持项（来源：AGENTS.md，3 项）

1. hcblasLt 的 `DGELU_BGRAD`/`DRELU_BGRAD` epilogue 不可用（真卡数值错误）→
   `bias_act_linear_dgrad_bgrad` 走 ATen 回退路径：数值已对齐 autograd，但失去单 kernel 融合收益。
2. `dropout_layer_norm` 仅预编译 14 个 hidden 宽度（256/512/768/1024/1280/1536/2048/2560/
   3072/4096/5120/6144/7168/8192），其它宽度需新增 kernel 文件并登记 `setup.py` sources。
3. fp8 注意力需新一代 Mars GPU 硬件（当前世代不支持）；FA2 无 fp8 kernel，传入 fp8 被
   运行时门控拒绝，报错文案与参照实现一致。

### 真卡机环境

- `~/fa-venv`：主包环境（flash_attn 2.6.3 主 wheel，含 `flash_attn_2_cuda` 扩展）；
- `~/venv-fa-subs` + `~/fa-subs-wheels`：四子包独立测试 venv 与子包 wheel（5 附件）；
- `~/fa-offline`：离线物料（依赖 wheel 集）。

### 测试状态

- **已有历史验证**：四子包 50/50 通过；主包真卡 fwd/bwd 通过（数据见上与移植仓库 AGENTS.md）。
- **待测**：阶段 2 真卡复测——运行 `code/run_tests.sh`（env：`VENV`/`TREE`/`HPCC_PATH`/`OUTDIR`），
  结果按日期落 `results/<YYYY-MM-DD>/`、日志落 `logs/<YYYY-MM-DD>/`。

## 结论（2026-12-19 实测）

**结果**：主包功能 4/4 ALL PASS（前向/causal/反向/bf16）；四子包 50/50（rotary/fused_dense/xentropy/dropout_layer_norm，fp16/bf16/fp32 vs torch 参考）。

**结论**：主包 fwd/bwd 与四子包全部通过；已知限制为 hcblasLt epilogue 回退、dropout_layer_norm 宽度覆盖、fp8 硬件门控（均非本轮新增）。

覆盖率、支持清单与不支持清单详见 `results/2026-12-19/summary.md`；运行日志见 `logs/2026-12-19/`；复现脚本 `code/run_tests.sh`。
