# flash-attention 算子真卡测试结果（2026-12-19）

**环境**：Mars GPU 真机（双卡，CUDA_VISIBLE_DEVICES=0），HPCC 3.10.2.6，torch 2.13.0+mars3.10.2.6
**入口**：主包 `python test_flash_attn.py`（fa-venv）；四子包 `python tools/test_fa_subs.py`（venv-fa-subs）
**日志**：`../logs/2026-12-19/flash-attention-main-2026-12-19.log`、`flash-attention-subs-2026-12-19.log`

## 结果与覆盖率

| 测试面 | 结果 | 覆盖率 |
|---|---|---|
| 主包功能（T1 前向 / T2 causal / T3 反向 / T4 bf16，vs 参考 softmax(QKᵀ/√d)V） | 4/4 ALL PASS | 100% |
| 四子包（rotary / fused_dense / xentropy / dropout_layer_norm，fp16/bf16/fp32 vs torch 参考） | 50/50（0 failed） | 100% |

## 支持清单（本轮实测通过）

- 主包 `flash_attn_func` / `flash_attn_varlen_func`：前向（non-causal、causal）、反向梯度、bf16；fp16 max|diff| 与参考对齐。
- `rotary_emb`：`apply_rotary` 前向 / 反向（conj），fp16/bf16/fp32（fp32 max|diff|≈4.8e-7）。
- `fused_dense_lib`：`linear_act_forward`（relu/gelu ± bias）、`bias_act_linear_dgrad_bgrad`（wgrad/dgrad/bgrad，wgrad max|diff|≈2.6e-4）。
- `xentropy_cuda_lib`：xentropy 前向（loss）/ `max_log_sum_exp` / 反向（fp32 loss≈1.9e-6）。
- `dropout_layer_norm`：fused dropout + layer norm 前向（±residual）/ 反向（dx0/dgamma/dbeta，fp16 fwd≈1.9e-3）。

## 不支持 / 已知限制（来源 AGENTS.md，非本轮新增）

1. hcblasLt `DGELU_BGRAD`/`DRELU_BGRAD` epilogue 不可用（真卡数值错误）→ `bias_act_linear_dgrad_bgrad` 走 ATen 回退（数值对齐 autograd，失去单 kernel 融合收益）。
2. `dropout_layer_norm` 仅预编译 14 个 hidden 宽度（256…8192），其它宽度需新增 kernel 并登记 sources。
3. fp8 注意力需新一代 Mars GPU 硬件；FA2 无 fp8 kernel，传入 fp8 被运行时门控拒绝（报错文案与参照一致）。

## 备注

- 442 个预生成重型 kernel（fwd/bwd，hdim≤256）随主 wheel 分发；本轮功能测试覆盖其 fwd/bwd 主路径。
- 复现：`../code/run_tests.sh`（VENV/FA_VENV/TREE/HPCC_PATH/OUTDIR 可覆盖，无凭据）。