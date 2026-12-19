# block-sparse-attn 测试方法

> 测试代码见 `../code/run_tests.sh`，结果与日志见 `../results/`、`../logs/`。

## 1. 测什么（算子面）

裁剪后的上游正确性套件（`block_sparse_tests/{fwd,fwdbwd}`），覆盖：

- dtype{fp16,bf16} × mha/gqa × head dim{32,64,128} × 2 seqlen 配置 ×
  3 causal 组合 × 2 dropout × 3 稀疏度（blockmask 0/0.3/1.0）；
- varlen padding、streaming + exact-streaming 掩码、sink/local window heads、
  alibi-free 路径；
- fwd 套件 432 用例；fwdbwd 套件 288 用例（同网格，前向+反向）。

## 2. 怎么测

上游测试代码 + 上游断言门禁原样运行；参考实现 = fp32 参考 + fp16 pytorch 参考
（门禁基准双参考）。运行前提：`VENV` 指向已安装 wheel 的 venv，`HPCC_PATH` 导出
（torch hpcc 集成以此为键）。

## 3. 判据（上游门禁）

- `maxdiff(kernel, fp32-ref) ≤ 2× maxdiff(fp16-pytorch-ref, fp32-ref)`（前向）；
  dq/dk/dv 为 3×；
- dropout 比例与请求一致（如 p=0.17 → 实测 0.172），fwd/bwd 复现相同模式；
- 历史余量宽裕（例 1024×1024 D=128 causal+dropout：fwd 0.00098 vs pt-ref 0.00195；
  dq/dk/dv 0.00195 vs 0.00195）；
- 辅助：stderr 零 HCR/runtime 报错。

## 4. 分类口径（与 torch 模板对应）

| 状态 | 判据 |
|---|---|
| 支持 | 执行成功且门禁判据通过 |
| 不支持 | 硬件/SDK 约束面（hdim32 反向 kBlockM=64 配置——已知错误配置，不在有效面内） |
| 错误 | 其他运行时失败（意外编译/launch/数值错误），逐条记录 |
| 跳过 | 未纳入套件的上游面（如未裁剪的上游额外测试） |

## 5. 产物

- `results/<YYYY-MM-DD>/`：逐套件 JSONL（passed/failed 计数 + 关键 maxdiff）；
- `logs/<YYYY-MM-DD>/`：套件运行日志（含 stderr 扫描结果）。

## 6. SDK 变更时的复测口径

换 SDK 必须复核：HPCC_16x16x16 atom 在位、LDSM 仿真行为（lane<32 限制）、
cp.async 同步仿真语义、64KB smem/block 限制（tile 重切分依据）。
冒烟门禁 = fwd 套件 432 用例。