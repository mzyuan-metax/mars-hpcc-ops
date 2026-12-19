# qwen-sparse-attn 算子真卡测试结果（2026-12-19）

**环境**：Mars GPU 真机（双卡，CUDA_VISIBLE_DEVICES=0），HPCC 3.10.2.6，torch 2.13.0+mars3.10.2.6（venv-qsa）
**入口**：`python tests/test_qsa_mars.py`（源码树 qwen-sparse-attn-mars-src）
**日志**：`../logs/2026-12-19/qwen-sparse-attn-2026-12-19.log`

## 结果与覆盖率

| 测试面 | 结果 | 覆盖率 |
|---|---|---|
| `qsa_sparse_paged_attention` 用例（prefill-hkv1 / d128-probe / out-buffer / prefill-flag-invariant 等） | ALL PASS | 100% |

## 支持清单（本轮实测通过）

- `qsa_sparse_paged_attention`（BF16 packed 选择缓冲，split-K + merge，任意 GQA）：
  - prefill-hkv1/out-buffer：max|diff|=7.812e-03（tol 3e-02）。
  - d128-probe（s_q=8, h_q=8, h_kv=1, d=128, page_size=16, num_blocks=32, topk=32）：max|diff|=7.812e-03（tol 3e-02）。
  - d128-probe/prefill-flag-invariant：max|diff|=0.000e+00（prefill flag 不变性精确成立）。
  - out-buffer 写出一致。

## 不支持 / 已知限制（来源 AGENTS.md）

1. 厂商 oracle 三方对比需 `KDA_VENDOR_SO` / oracle .so 注入（可选，非必需路径）。
2. split-K 稀疏 GQA 的 topk 选择缓冲语义依赖 packed 布局（契约见 AGENTS.md）。
3. 量化（int8/fp8）路径不在本轮覆盖（BF16 主路径）。

## 备注

- 三不变量（prefill-flag / out-buffer / d128 一致性）全过。
- 复现：`../code/run_tests.sh`（run_vendor_oracle/compare_vendor CLI 参数见 AGENTS.md）。