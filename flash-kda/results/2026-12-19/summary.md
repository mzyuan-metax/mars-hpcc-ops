# flash-kda 算子真卡测试结果（2026-12-19）

**环境**：Mars GPU 真机（双卡，CUDA_VISIBLE_DEVICES=0），HPCC 3.10.2.6，torch 2.13.0+mars3.10.2.6（venv-kda）
**入口**：`python tests/test_fwd_mars.py`（源码树 flash-kda-mars-src；vs torch_ref_kda 参考）
**日志**：`../logs/2026-12-19/flash-kda-2026-12-19.log`

## 结果与覆盖率

| 测试面 | 结果 | 覆盖率 |
|---|---|---|
| `fwd` / `get_workspace_size`（vendored fla fused_recurrent_kda，K=V=128） | ALL PASS（err_ratio≤1e-2 判据） | 100% |

## 支持清单（本轮实测通过，vs torch_ref 参考）

| 用例 | err_ratio | max_abs | finite |
|---|---|---|---|
| nostate_T512_H4 | 4.77e-03 | 4.88e-04 | True |
| state_bf16_T256_H2（含 state） | 5.06e-03（state 3.29e-03） | 2.44e-04 | True |
| varlen_[130,300]_H2（含 state） | 4.83e-03（state 3.19e-03） | 2.44e-04 | True |
| gN0_8_T256_H2 | 5.05e-03 | 2.44e-04 | True |

全部 err_ratio < 1e-2 判据、输出 finite。

## 不支持 / 已知限制（来源 AGENTS.md）

1. **SM90 CUDA 内核轨死路**（htcore 无对应指令）；走 fla `fused_recurrent_kda` 内核路线。
2. `chunk_kda` 编译失败（工具链缺口，实证）——本轮未覆盖 chunk 路径。
3. 厂商 oracle（`KDA_VENDOR_SO` .so）为可选对比，非必需。
4. K=V=128 固定（fused_recurrent_kda 契约）。

## 备注

- 纯 Python + Triton（fla 路线）；torch_ref 判据。
- 复现：`../code/run_tests.sh`（KDA_VENDOR_SO 可选注入）。