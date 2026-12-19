# flagtree 算子真卡测试结果（2026-12-19）

**环境**：Mars GPU 真机（双卡，CUDA_VISIBLE_DEVICES=0），HPCC 3.10.2.6，torch 2.13.0+mars3.10.2.6（venv-flagtree，flagtree 0.5.0+mars3.10.2.6）
**入口**：`python flagtree_verify.py`（FLAGTREE_BACKEND=mars）
**日志**：`../logs/2026-12-19/flagtree-2026-12-19.log`

## 结果与覆盖率

| 测试面 | 结果 | 覆盖率 |
|---|---|---|
| mars 后端 kernel 面（vs torch eager 参考 + 厂商 wheel 对拍） | SUMMARY 8/8 PASS | 100% |

## 支持清单（本轮实测通过）

- `vector-add` / `sum` / `matmul` / `softmax` / `atomic_add` 等 kernel：vs torch eager 参考一致。
- `matmul_bfloat16`：max|diff|=8.392e-05（rel=8.176e-07）。
- `softmax_f32`：max|diff|=3.725e-09。
- `atomic_add_f32`：max|diff|=4.959e-05。
- 与厂商 wheel 位级一致（对拍通过）。

## 不支持 / 已知限制（来源 AGENTS.md）

1. hctle / TLE 未移植。
2. 插件静态链形态（vs 厂商动态）。
3. pyhtshmem / triton_dist 未集成。
4. mathlib.bc 复用（非独立构建）。
5. fp4 未专项验证。

## 备注

- FlagTree 为 Triton 编译器后端（FLAGTREE_BACKEND=mars、HPCCBackend/HpccDriver、target(backend='hpcc')），非算子库；kernel 面即其验证对象。
- 复现：`../code/run_tests.sh`（VERIFY_SCRIPT 变量注入验证脚本）。