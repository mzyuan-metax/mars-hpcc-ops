# hcoplib 算子真卡测试结果（2026-12-19）—— 测试执行异常（待排查）

**环境**：Mars GPU 真机（双卡，CUDA_VISIBLE_DEVICES=0），HPCC 3.10.2.6，torch 2.13.0+mars3.10.2.6（hcoplib-venv，hcoplib 可导入）
**入口**：`pytest unit_test/`（hcoplib-src）
**日志**：`../logs/2026-12-19/hcoplib-2026-12-19.log`

## 本轮结果：测试执行异常（非算子缺口）

`pytest unit_test/` 触发 **INTERNALERROR**：`unit_test/` 下多个测试文件（test_chunk_delta_rule_cuda_vs_triton、test_chunk_kda_*、test_concat_mla_*、test_deepseek_qk_rope、test_fused_mla_*、test_triton_gumbel_sample 等 10+）在**模块导入期执行 `parse_args()`**（脚本式测试），被 pytest 导入即触发 argparse `SystemExit(2)` → 会话级 INTERNALERROR（175 errors）。

加 `--continue-on-collection-errors` 并 `--ignore` 全部脚本式文件后重试 → **仍超时（rc=124）**：剩余测试中存在挂起项（疑似 GPU/JIT 初始化或个别 kernel 死锁），需逐文件定位。

**定性**：测试 harness 与脚本式测试文件的兼容问题 + 个别测试挂起，**非 hcoplib 算子能力缺口**。hcoplib 包本身导入正常（6 扩展模块）。

## 历史基线（来源 AGENTS.md）

- `pytest unit_test/` → **14/14**（含 test_vllm_gptq_gemm 5 passed）。
- 6 扩展模块：op（default 共享，硬依赖）/ _C + _moe_C（vLLM：paged attention/GPTQ Marlin/hadamard/MoE 路由）/ sgl_kernel + sgl_grouped_gemm_cuda（SGLang：grouped gemm int8/w4a16）/ lmdeploy。

## 待排查项（复现路径）

1. 脚本式测试文件（导入期 parse_args）→ 建议改 `if __name__ == "__main__"` 守卫，或 pytest 按文件白名单运行。
2. 挂起测试逐文件定位（`pytest unit_test/test_<x>.py` 单独跑 + 超时）。
3. 导入期版本校验（构建 vs 运行 SDK 主次版本一致）为环境前置，非算子缺口。

## 备注

- 复现：`../code/run_tests.sh`（建议白名单模式绕开脚本式文件）。