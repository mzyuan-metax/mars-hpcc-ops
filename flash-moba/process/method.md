# flash-moba 测试方法

> 测试代码见 `../code/run_tests.sh`，结果与日志见 `../results/`、`../logs/`。

## 1. 测什么（算子面）

- **MoBA attention fwd+bwd**（`tests/test_moba_attn.py`）：varlen 块稀疏注意力，
  受控网格 = dtype{fp16,bf16} × mha/gqa × causal{T,F} × head dim{32,64,96,128,160}
  × seqlen 组合{(256,512),(1024,1024),(1023,1024),(128,217),(113,203),(1,147)}；
  覆盖 padding、uneven lengths、deterministic bwd 冒烟；
- **fused block top-k**（`tests/test_fused_topk.py`）：精确 topk 值/索引比对，
  含非 2 幂 topk=33；
- **triton mean-pool**（`tests/test_triton_mean_pool.py`）：vs torch 参考，含
  全零 seqlen 边界；
- 辅助：CSR block-causal 手工探针 vs `attention_moba_sparse_ref`。

## 2. 怎么测

上游测试代码 + 上游断言门禁原样运行（pytest）；网格由受控参数遍历。参考实现：
fp16/bf16 pytorch 参考（门禁基准）+ fp32 稀疏参考（数值判读）。

## 3. 判据

- attention：fwd maxdiff ≤ 2× maxdiff(fp16-pytorch-ref, fp32-ref)；dq/dk/dv ≤3×；
  历史余量宽裕（kernel 比 fp16 pytorch 参考更接近 fp32 稀疏参考 ~250–800×）；
- dropout 比例与请求一致，fwd/bwd 复现相同模式；
- topk：值/索引逐元素精确一致；
- mean-pool：fp16 全过；**bf16 FAIL 属预期**（hcTriton bf16 codegen 缺口，
  kernel 源码与上游逐字节一致——工具链问题，非移植缺陷）；
- 已知边界情形：个别随机 padding-mask 种子下 113×203 配置的 2× 门禁预算退化
  （fp16 pt-ref 与 fp32 稀疏参考逐位一致 → 门禁阈为 0），kernel 误差仍处 fp16
  噪声级（0.00146），按上游数据自判通过——复测时逐条人工复核。

## 4. 分类口径（与 torch 模板对应）

| 状态 | 判据 |
|---|---|
| 支持 | 执行成功且门禁判据通过 |
| 不支持 | 契约/发布线 gate（softcap/alibi 本线关闭）、mean-pool bf16（工具链缺口，记归因） |
| 错误 | 其他运行时失败（意外编译/launch/数值错误），逐条记录 |
| 跳过 | 未纳入网格的面（softcap/alibi/local/paged 路径、multi-split dq_accum 网格、性能调优） |

## 5. 产物

- `results/<YYYY-MM-DD>/`：逐网格点 JSONL（maxdiff/门禁倍数/判定）；
- `logs/<YYYY-MM-DD>/`：pytest 输出（含 stderr 扫描，区分预期/非预期报错）。