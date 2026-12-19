# flash-linear-attention 测试方法

> 测试代码见 `../code/run_tests.sh`，结果与日志见 `../results/`、`../logs/`。

## 1. 测什么（算子面）

fla 全库（372 .py）的主干算子族 + 模型层链路，本轮覆盖面：

- **GDN/gated_delta_rule**：chunk（fwd/bwd）、fused_recurrent、fi_chunk_gated_delta_rule
  （varlen prefill 风格 API）；
- **simple_gla / delta_rule / linear_attn / kda**：chunk + fused_recurrent 路径
  （bf16 广谱探针）；
- **modules**：activations（swiglu 等）、layernorm（RMSNorm/LayerNorm）——经模型
  E2E 覆盖；
- **模型层**：GDN 模型 modeling（定长/varlen 前向一致性、反向、generation KV cache
  增量解码）。

不覆盖面（如实记录）：ops/cp（多卡）、modules/conv cp/cuda 子路径、tilelang backend、
nsa/moba/path_attn/titans/ttt 族。

## 2. 怎么测

| 层 | 入口 | 参考 |
|---|---|---|
| 厂商对照 | `tests/mars/oracle_dump.py --suite all`（本树 + 厂商 venv 各跑，固定种子）→ `oracle_compare.py` | 厂商 wheel（隔离 venv，只读） |
| 精度门 | `tests/mars/grad_check_gdn.py bf16 fp16` | 同种子 fp32 前向+反向 |
| 缺口扫描 | `tests/mars/probe_bwd_sweep.py` | 编译/运行成功性 + 可用性结论 |
| 上游门禁 | pytest 子集（test_gated_delta/test_solve_tril/test_utils） | naive fp32 参考（conftest NaN 投毒防护） |
| 模型 E2E | `tests/models/test_modeling_gated_deltanet.py` | 上游测试自带门禁（含 varlen 一致性 diff=0） |

## 3. 判据

- 厂商对照：max_abs ≤5e-2 且 err_ratio ≤1e-2（RMS diff/RMS ref）；本树 Triton vs
  厂商 native 在 bf16 噪声级一致（历史 max_abs=1.22e-4）；
- 梯度检查：o/dq/dk/dv err_ratio ≤5.1e-3 量级（bf16/fp16 双档）；
- 探针：chunk_kda 反向 FAIL 属**预期**（hcTriton 工具链缺口，非本树缺陷）；其余 7 族须 OK；
- pytest/E2E：全通过（历史 122/122 + 3/3）；
- 辅助：全部验证日志 grep `HCR|ATU trap|ht error|runtime error|TRAP` 计数为 0。

## 4. 分类口径（与 torch 模板对应）

| 状态 | 判据 |
|---|---|
| 支持 | 执行成功且精度/门禁判据通过（含 Triton 回退替代 native 的情形，数值等价验证） |
| 不支持 | 工具链/契约缺口导致的确定性不可用（chunk_kda 反向、FLA_USE_CUDA_GRAPH 等），记明归因 |
| 错误 | 其他运行时失败（意外编译/launch/数值错误），逐条记录 |
| 跳过 | 未纳入覆盖面（cp/tilelang/nsa 等族、transformers 4.x、上游全量矩阵） |

## 5. 产物

- `results/<YYYY-MM-DD>/`：oracle 逐用例 JSONL（max_abs/err_ratio/逐位一致标记）、
  梯度检查与探针汇总表；
- `logs/<YYYY-MM-DD>/`：各轨道运行日志（ours/vendor 双侧）+ stderr 扫描。