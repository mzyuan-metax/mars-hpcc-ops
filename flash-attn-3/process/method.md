# flash-attn-3 测试方法

> 测试代码见 `../code/run_tests.sh`，结果与日志见 `../results/`、`../logs/`。

## 1. 测什么（算子面）

FlashAttention-3 公共 API 的 6 个函数（dense / qkvpacked / varlen / with_kvcache /
combine / scheduler_metadata），重点覆盖：

- dense 前向矩阵：fp16/bf16 × D64/D128 × fwd/causal × MQA/GQA × softcap ×
  sliding window × softmax_scale；
- varlen（cu_seqlens + seqused_k）；
- with_kvcache：paged（page_table）、cache_batch_idx、rotary append、
  return_softmax_lse 4 元组；
- 报错契约：fp8 门控、qv 门控、backward/combine/scheduler NotImplementedError、
  int64 cache_seqlens、rotary 缺 k/v。

## 2. 怎么测

| 层 | 入口 | 参考 |
|---|---|---|
| 数值 | `tests/fa3_e2e.py`（32 项） | fp32 精确参考（einsum 精确 softmax、底右 causal、GQA 头展开；CPU/GPU 浮点精确域） |
| 报错契约 | `tests/fa3_error_parity.py` | 厂商参照 venv 同脚本输出逐条比对（类型 + 文案） |
| 厂商对照 | 同 e2e 脚本 `--dump`/`--compare` 双跑 | 厂商 wheel 装隔离 venv（只读参照） |

## 3. 判据

- e2e：vs fp32 参考 max|diff| 与历史基线同量级（fp16 ≤~1.2e-3、bf16 ≤~8.5e-3、
  cos≈1）；lse ≤1e-6；stderr 零 HCR 报错。
- 厂商对照：max|diff| 为双方各自舍入噪声量级（≤~4e-3），无系统性偏移；
  kvcache k/v-append 与 rotary-append 两族为**预期差异**（厂商忽略 k/v，本包按
  文档纠正），不列入对齐判定。
- 报错契约：类型 + 文案完全一致；两处有意差异（seqused_q、with_kvcache
  cu_seqlens_q）按文档化口径核对。

## 4. 分类口径（与 torch 模板对应）

| 状态 | 判据 |
|---|---|
| 支持 | 执行成功且精度/契约判据通过 |
| 不支持 | 契约门控报错（fp8/qv/backward/combine/scheduler——预期行为，报错即「按契约不支持」） |
| 错误 | 非预期运行时失败（编译/launch/数值崩溃/意外 NaN），逐条记录 |
| 跳过 | 未纳入本轮覆盖面的面（如性能基准、非常用 head_dim 档） |

## 5. 产物

- `results/<YYYY-MM-DD>/`：e2e 逐用例 JSONL（max|diff|/cos）+ 报错契约比对表；
- `logs/<YYYY-MM-DD>/`：本包与厂商 venv 双侧运行日志。