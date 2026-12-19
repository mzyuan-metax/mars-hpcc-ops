# qwen-sparse-attn 测试方法

> 测试代码见 `../code/run_tests.sh`，结果与日志见 `../results/`、`../logs/`。

## 1. 测什么（算子面）

`qsa_sparse_paged_attention` 单 API（BF16、packed 选择缓冲）：split-K 稀疏 GQA
kernel + merge kernel 完整数据流。用例覆盖：

- **prod-***：Qwen4 生产形态（head_dim=256/h_q=16/h_kv=2/bf16，decode s_q=16
  topk=64、prefill s_q=64 topk=2048）；
- **gqa*-hkv1**：厂商可运行形态（h_kv=1）；
- **edge-***：空行/单元素/满 topk/-1/越界项（无效项掩码判据）；
- **d128 / small-gqa4 / mha-group1 / gated**：head_dim、group、门控扩展形态。

## 2. 怎么测（三方对比 + 不变量）

1. **语义参考**：FP32 gather 式纯 PyTorch 实现（严格按文档契约：packed 计数列、
   block_table 逻辑页→物理块映射、GQA 头分组、无效项丢弃）；
2. **厂商 oracle**：厂商 wheel 装隔离 venv（只读），同输入跑厂商 API，三方对比
   （ours-vs-ref / ours-vs-vendor / vendor-vs-ref；`--dump-cases` 产出对比输入）；
3. **不变量**：`use_prefill_config` 翻转输出逐位不变；`out=` 原地写入且 data_ptr
   一致；ours 跨进程运行逐位确定（run-a vs run-b diff=0）。

## 3. 判据

- bf16 max|diff| ≤ 3e-2（判过线；历史实测 ours-vs-ref ≤1.56e-2、cos ≥0.99995）；
- 输出全有限；无效项（-1/越界）不污染输出（本树按契约掩码；厂商不掩码——
  edge-hkv1 用例 vendor-DIVERGES 属厂商缺陷取证 F3，本树判 PASS）；
- 三项不变量全部成立；stderr 零 HCR/runtime 报错。

## 4. 分类口径（与 torch 模板对应）

| 状态 | 判据 |
|---|---|
| 支持 | 执行成功且三方对比/不变量判据通过 |
| 不支持 | 契约裁剪项（backward 不存在、FP8-e4m3 未移植、compress_ratio/selection_count_hint no-op）——按契约记「不支持（设计裁剪）」 |
| 错误 | 其他运行时失败（hcTriton 编译失败/launch 失败/stride 断言），逐条记录 |
| 跳过 | 性能基准（未开展）；h_kv>1 与非 256 d 的厂商对照（厂商不可运行，仅 FP32 参考口径） |

## 5. 产物

- `results/<YYYY-MM-DD>/`：逐用例 JSONL（三方 max|diff|/cos/不变量/判定）；
- `logs/<YYYY-MM-DD>/`：ours/vendor 双侧运行日志（含 stderr 扫描）。