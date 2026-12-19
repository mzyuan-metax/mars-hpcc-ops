# flash-attention 测试方法

> 测试代码见 `../code/run_tests.sh`，结果与日志见 `../results/`、`../logs/`。

## 1. 测什么（算子面）

- **主包 `flash_attn`**（`flash_attn_2_cuda` 扩展）：`flash_attn_func` /
  `flash_attn_varlen_func` 的前向（non-causal/causal）与反向梯度，fp16/bf16，
  MQA/GQA，head dim ≤256。
- **四子包**（独立 wheel）：`fused_dense_lib`（linear_act_forward、
  bias_act_linear_dgrad_bgrad）、`xentropy_cuda_lib`（fwd loss/max_log_sum_exp/bwd）、
  `dropout_layer_norm`（fwd ±residual / bwd dx0/dgamma/dbeta）、`rotary_emb`
  （apply_rotary fwd/bwd）。

## 2. 怎么测

| 层 | 入口 | 参考实现 |
|---|---|---|
| 主包 | `code/run_tests.sh` 内联检查（fwd 逐用例 vs 解析参考；bwd 经 autograd vs torch 参考 autograd） | `softmax(QKᵀ/√d)V`（fp32 域计算） |
| 子包 | 移植仓库 `tools/test_fa_subs.py`（缺省全部四子包） | torch 参考实现（fp16/bf16/fp32 三档） |

## 3. 判据

- 主包：fwd/bwd `max|diff|` 与历史基线同量级（fp16 ≈5e-4）；脚本门禁取宽松阈
  （worst < 5e-2）仅作「明显回归」拦截，精确判读以数值记录为准。
- 子包：沿用 `test_fa_subs.py` 内置容差（历史 50/50 通过；判例 rotary fp16≈1.6e-3、
  xentropy fp32≈1.9e-6、layer_norm fp16≈1.9e-3、fused_dense wgrad≈2.6e-4）。
- 辅助判据：stderr 零 HCR/runtime 报错（日志 grep）。

## 4. 分类口径（与 torch 模板对应）

| 状态 | 判据 |
|---|---|
| 支持 | 执行成功且精度判据通过 |
| 不支持 | 干净的 not-implemented/门控报错家族（如 fp8 输入的运行时门控拒绝——预期行为，记「不支持（按契约）」） |
| 错误 | 其他运行时失败（编译/launch/数值崩溃），逐条记录供人工复核 |
| 跳过 | 未纳入本轮覆盖面的面（如 varlen 长序列大 shape、未预编译 hidden 宽度） |

## 5. 产物

- `results/<YYYY-MM-DD>/`：逐用例 JSONL（fwd/bwd max|diff|）+ 子包汇总；
- `logs/<YYYY-MM-DD>/`：运行日志（含 stderr 扫描）。