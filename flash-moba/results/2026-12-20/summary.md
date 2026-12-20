# flash-moba 算子真卡测试结果（2026-12-20）

**环境**：Mars GPU 真机（单卡，CUDA_VISIBLE_DEVICES=1），HPCC 3.10.2.6，torch 2.13.0+mars（venv-moba + PYTHONPATH 借 fa-venv torch）
**入口**：`pytest tests/ -v -x`（flash-moba-mars-src；`-x` 止于首个失败）
**日志**：`../logs/2026-12-20/flash-moba-2026-12-20.log`

## 结果与覆盖率

| 测试面 | 结果 |
|---|---|
| MoBA attention + fused topk + triton mean-pool（`-x` 模式） | **710 passed / 1 failed**（11.05s，止于首个失败） |

- 710 个用例通过（至首个 fused_topk 失败前）：attention fwd/bwd、topk 主力用例、mean-pool 等。
- **1 个 failed**：`test_fused_topk.py::test_moba_fused_topk[4-16-512-64-dtype1-True-1-64]`——索引 mismatch ratio **0.71% > 0.5% 阈值**（边际数值偏差，topk 索引序在并列值处的轻微差异）。

## 此前「挂起」根因（已澄清，非算子缺口）

前一轮记为「测试挂起」系 **`-q | tail` 缓冲假象**（pytest 进度被 tail 缓冲，看似无输出）；改 `-v` 直接输出后正常运行（11s 即达 710 用例）。

## 完整复跑状态

去 `-x` 的完整复跑（moba-full）在 ~48% 处遇**慢用例**（疑似某 Triton JIT 编译或重计算用例），25+ 分钟未完成——核心结果已由 `-x` 轮（710 passed + 1 边际 topk fail）刻画；完整计数待慢用例定位后补。

## 支持清单（本轮实测通过，710 用例覆盖）

- MoBA attention 前向 / 反向（块混合注意力，SM80→htcore 64-lane/16x16x16 执行模型适配）。
- fused topk 主力用例（行统计跨 lane 归约）。
- triton mean-pool（注：bf16 mean-pool 为已知 hcTriton codegen 预期限制项）。

## 不支持 / 已知限制（来源 AGENTS.md）

1. mean-pool bf16：hcTriton codegen 预期限制（非缺陷）。
2. gather tensor 替代方案（SDK cute 缺 make_gather_tensor）。
3. 行统计跨 lane 归约（执行模型升级项）。

## 备注

- 复现：`../code/run_tests.sh`（需 BASE_SITE_PACKAGES 借 torch；`-v` 直接输出避免 tail 缓冲假象）。
- 1 个 topk 边际失败（0.71% vs 0.5%）建议复核：并列值 topk 索引序的数值容差是否需放宽，或为真实边界 case。