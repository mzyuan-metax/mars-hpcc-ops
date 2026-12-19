# flash-prefill 测试方法

> 测试代码见 `../code/run_tests.sh`，结果与日志见 `../results/`、`../logs/`。

## 1. 测什么（算子面）

块稀疏 prefill 前向（native BSHD + varlen 两路径，MHA/GQA，fp16/bf16）及其内部
kernel 面（块均值/块打分/阈值选块/块稀疏 flash 前向）。上游无测试，本树新增
`tests/test_flash_prefill_mars.py`。

## 2. 怎么测（判据设计）

**还原判据**：把稀疏阈值放宽到全选（alpha=0、window 覆盖全序列、attention_sink=0、
last_n_blocks_full ≥ tile 数），此时块稀疏 kernel 必须还原 dense attention——以
dense causal attention（fp32 数学）为参考。覆盖：

- native forward：fp16 MHA、bf16 MHA、fp16 GQA（Hq=8/Hk=2, D=128）；
- varlen forward（cu_seqlens 打包，2 条序列 384/256）：fp16 + bf16；
- 稀疏路径 sanity（默认阈值参数，S=1024）：输出有限性与量级检查（非精确判据）。

## 3. 判据

- 输出全有限（无 NaN/Inf）；
- `max|diff|` vs dense 参考：fp16 ≤ 2e-2、bf16 ≤ 5e-2（历史实测 fp16 ~1e-3、
  bf16 ~8e-3，余量宽裕）；
- autotune 全配置跑通、无 HCR 报错；
- 辅助：stderr 零 HCR/runtime 报错；`private memory` 告警 → 单配置 sweep 排查
  （预期已裁剪大 tile 高 stage band，不应再出现）。

## 4. 分类口径（与 torch 模板对应）

| 状态 | 判据 |
|---|---|
| 支持 | 执行成功且还原判据通过 |
| 不支持 | 契约固有约束（backward 不存在、key_len≠query_len、varlen block_size≠k_stride）——按契约拒绝或不在面内 |
| 错误 | 其他运行时失败（hcTriton 编译失败/launch 失败/private memory 溢出），逐条记录 |
| 跳过 | 未纳入覆盖面（ruler/mllm/patches 集成脚本、torch.compile 路径） |

## 5. 产物

- `results/<YYYY-MM-DD>/`：逐用例 JSONL（dtype/路径/max|diff|/判定）；
- `logs/<YYYY-MM-DD>/`：运行日志（含 stderr 扫描结果）。