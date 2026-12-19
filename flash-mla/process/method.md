# flash-mla 测试方法

> 测试代码见 `../code/run_tests.sh`，结果与日志见 `../results/`、`../logs/`。

## 1. 测什么（算子面）

- `get_mla_metadata`：MLA 解码调度元数据生成；
- `flash_mla_with_kvcache`：MLA paged-KV 解码前向——fp16/bf16、Multi-Token
  Prediction ≥1、paged kvcache（block size = 2^n，覆盖 block 1/16/64）、
  causal/varlen 组合。

仅解码路径（prefill 不在本算子面内）。

## 2. 怎么测

单入口 `tests/test_flash_mla.py`（随移植仓库）：`flash_mla` 输出 vs 参考 SDPA
（fp32 语义域），多 shape 网格遍历。运行前提：`VENV` 指向已安装 flash_mla wheel
的 venv（torch/hcTriton 经 site-packages 桥接），`HPCC_PATH` 指向 SDK。

## 3. 判据

- cos < 1e-5（bf16 + fp16 全 shape 网格；历史验证口径）；
- 输出全有限、无 NaN；stderr 零 HCR/runtime 报错；
- 报错路径：不支持输入（如非法 block size）应按契约报错。

## 4. 分类口径（与 torch 模板对应）

| 状态 | 判据 |
|---|---|
| 支持 | 执行成功且 cos/有限性判据通过 |
| 不支持 | 契约边界（prefill、fp8/int8 量化路径、非法 paged 布局）——按契约拒绝或明确不在面内 |
| 错误 | 其他运行时失败（编译/launch/数值崩溃），逐条记录 |
| 跳过 | 未纳入覆盖面（benchmark 性能基线本轮不作判据） |

## 5. 产物

- `results/<YYYY-MM-DD>/`：逐 shape JSONL（cos/max|diff|/判定）；
- `logs/<YYYY-MM-DD>/`：运行日志（含 stderr 扫描结果）。