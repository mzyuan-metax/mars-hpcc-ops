# flash-attn-3 测试结论与盘点

flash-attn-3（FlashAttention-3 公共 API 的 Mars HTHPCC 源码实现）测试记录。
结论**倒序排列（最新测试日期在前）**；本轮先完成盘点，真卡测试结论以「待测」占位。
测试方法见 `process/method.md`；复现脚本见 `code/run_tests.sh`；原始数据见 `results/`、日志见 `logs/`。

## 盘点（2026-12-19）

**项目定位**：FlashAttention-3 公共 API 的 Mars HTHPCC 栈源码实现——纯 Python 适配层
（无自有编译扩展，`py3-none-any` wheel），按参数形态路由到底座 FA2 2.6.3 的三个入口
（fwd / varlen_fwd / fwd_kvcache），forward-only 契约对齐厂商版。
**对应移植仓库**：flash-attn-3-mars（tag v3.0.0）。

### 算子面盘点（来源：AGENTS.md）

| API（6 个公共函数 re-export） | 说明 |
|---|---|
| `flash_attn_func` | dense 前向，布局 [B,S,H,D]；MQA/GQA、causal（底右对齐）、sliding window、softcap（tanh-cap）、softmax_scale |
| `flash_attn_qkvpacked_func` | qkvpacked 5d / 4d GQA-packed |
| `flash_attn_varlen_func` | cu_seqlens + seqused_k（C++ 直调 FA2 `varlen_fwd`） |
| `flash_attn_with_kvcache` | page_table（paged）、cache_batch_idx、cache_leftpad、rotary（interleaved）、k/v 原地 append、return_softmax_lse 4 元组 |
| `flash_attn_combine` | `NotImplementedError`（契约对齐厂商 forward-only） |
| `get_scheduler_metadata` | `NotImplementedError`（同上） |

调度面（attention_chunk/num_splits/pack_gqa/sm_margin/scheduler_metadata）接受并忽略
（厂商实测无操作，行为一致）；fp8 输入门控报错（需新一代 Mars GPU 硬件）。

### 测试命令与期望结果（已有验证数据）

| 测试 | 入口 | 期望结果（历史验证数据，2026-12-18） |
|---|---|---|
| e2e 矩阵 | `tests/fa3_e2e.py`（32 项，vs fp32 精确参考；`--dump`/`--compare` 双跑） | **32/32 PASS**；fp16 D64/128 max\|diff\| 3.5e-4~1.2e-3、bf16 2.2e-3~8.5e-3、cos≈1；stderr 零 HCR 报错 |
| 报错契约 | `tests/fa3_error_parity.py`（本包 vs 厂商 venv 逐条比对） | 完全一致（fp8/qv/backward/combine/scheduler 等类型+文案）；有意差异 2 处（seqused_q、with_kvcache cu_seqlens_q——厂商路径损坏，本包显式 NotImplementedError） |
| 厂商 oracle 对比 | 同脚本厂商 venv `--compare` | max\|diff\| 2.4e-4~3.9e-3（= 双方各自舍入噪声，无系统性偏移）；kvcache bf16 逐位一致 |

### 已知限制 / 不支持项（来源：AGENTS.md §6，5 项）

1. forward-only（契约对齐厂商，非能力上限；FA2 内核本身有反向但按契约未暴露）。
2. kvcache 无 split-KV 并行（FA2 splitkv kernel 在当前 Mars GPU 上 num_splits>1 触发
   硬件 trap，强制 1 规避；仅损失解码并行度，数值不受影响）。
3. fp8 全架构不支持（FA2 无 fp8 kernel；门控报错文案与厂商一致）。
4. qv / seqused_q / with_kvcache varlen-decode 面（cu_seqlens_q/cu_seqlens_k_new/
   rotary_seqlens）不支持（显式 NotImplementedError）。
5. 性能未基准（目标是 API/行为契约对齐与正确性）。

### 真卡机环境

- `~/venv-fa3-port`：隔离 venv（`--system-site-packages` + `.pth` 桥接 fa-venv 的
  torch/flash_attn 2.6.3 hpcc 底座）；
- `~/fa3-port-wheels`：本包 wheel（`flash_attn_3-3.0.0+mars<SDK>torch<torch>-py3-none-any.whl`）。

### 测试状态

- **已有历史验证**：32/32 e2e + 报错契约对齐 + 厂商双对比（2026-12-18，数据见上）。
- **待测**：阶段 2 真卡复测——运行 `code/run_tests.sh`，结果按日期落
  `results/<YYYY-MM-DD>/`、日志落 `logs/<YYYY-MM-DD>/`。

## 结论（2026-12-19 实测）

**结果**：FA3 公共 API e2e 32/32，0 FAIL（ALL PASS）。

**结论**：forward-only 公共 API 契约全部通过；backward 不在契约内（设计如此）。

覆盖率、支持清单与不支持清单详见 `results/2026-12-19/summary.md`；运行日志见 `logs/2026-12-19/`；复现脚本 `code/run_tests.sh`。
