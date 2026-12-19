# flash-mla 算子真卡测试结果（2026-12-19）

**环境**：Mars GPU 真机（双卡，CUDA_VISIBLE_DEVICES=0），HPCC 3.10.2.6，torch 2.13.0+mars3.10.2.6（fa-venv，flash_mla 1.0.1+torch2.13）
**入口**：`pytest tests/test_flash_mla.py -v`（flash-mla-mars-src）
**日志**：`../logs/2026-12-19/flash-mla-ops-test-2026-12-19.log`

## 结果与覆盖率

| 测试面 | 结果 | 覆盖率 |
|---|---|---|
| paged decode 注意力 checkin 组合（dtype/causal/varlen/seqlen/head/block 参数化） | **384 passed / 1 error**（305s） | 384/385 ≈ 99.7% |

> 唯一 error 为 **pytest fixture 问题**（未装饰的 `test_flash_mla(b, s_q, …)` 函数参数被 pytest 误解析为 fixture，`fixture 'b' not found`）——**测试 harness 缺陷，非算子缺口**；参数化入口 `test_flash_mla_checkin[...]` 全过。运行中的 OOM 告警为缓存分配器对超大组合的瞬时回收，绝大多数组合最终通过。

## 支持清单（本轮实测通过）

- `get_mla_metadata` / `flash_mla_with_kvcache`（paged decode）：
  - fp16/bf16（dtype0/dtype1）；
  - causal / non-causal（True/False）；
  - varlen / 非 varlen；
  - seqlen 512/576 等、h_q 1/128、h_kv、d=128、block_size 32768/4096 等参数化组合；
  - MTP≥1（multi-token prediction）。
- cos<1e-5 判据（历史基线）与本轮 checkin 组合一致。

## 不支持 / 已知限制（来源 AGENTS.md）

1. 依赖 hctlass 源码（kernel 构建链）。
2. paged kvcache block size 须 2^n。
3. fp8 路径需新一代硬件（同 FA 系）。

## 备注

- 复现：`../code/run_tests.sh`（VENV 必填；TREE 默认 $HOME/FlashMLA，实卡机为 flash-mla-mars-src）。
- 建议：`test_flash_mla` 未装饰函数加 `@pytest.mark.parametrize` 或并入 checkin 入口，消除 fixture error。