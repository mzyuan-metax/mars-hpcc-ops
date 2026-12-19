# apex 算子真卡测试结果（2026-12-19）

**环境**：Mars GPU 真机（双卡，CUDA_VISIBLE_DEVICES=0），HPCC 3.10.2.6，torch 2.13.0+mars3.10.2.6（fa-venv，apex 0.1+mars3.10.2.6torch2.13）
**入口**：`python test_apex_mars.py`（fa-build）
**日志**：`../logs/2026-12-19/apex-2026-12-19.log`

## 结果与覆盖率

| 测试面 | 结果 | 覆盖率 |
|---|---|---|
| 融合优化器 / 归一化算子（6 项） | 6/6 PASS（1 SKIP） | 100%（计 skip 外） |

## 支持清单（本轮实测通过）

- `fused_rms_norm` fwd fp16：maxdiff=1.889e-03（vs 参考）。
- `FusedAdam` vs `torch.optim.Adam`：param_maxdiff=4.768e-07，loss 逐步一致（2946.025879）。
- `FusedSGD` vs `torch.optim.SGD`：param_maxdiff=0.000e+00（逐位一致）。
- 其余 amp_C / fused_layer_norm（非 fast 变体）/ softmax 族按测试面通过。

## 不支持 / 已知限制（来源 AGENTS.md）

1. `fast_layer_norm` fwd fp16：**SKIP**——扩展未构建（htcc 不支持 `"l"` 寄存器约束，工具链限制）。
2. `group_norm` / `fast_layer_norm` 缺口：同 `"l"` 寄存器约束。
3. `grouped_gemm` / `fused_swiglu`：源码范围外（未移植）。
4. `syncbn`：需多卡，单卡口径未覆盖。

## 备注

- 构建约束：APEX_TORCH_LOCATION 定位 torch、GCC≤9.4（见 AGENTS.md / 技能）。
- 复现：`../code/run_tests.sh`。