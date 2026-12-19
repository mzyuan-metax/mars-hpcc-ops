# apex 测试方法

> 对齐 mars-hpcc-ops 约定（见 `../../README.md`；口径基准：`../../torch/process/op-coverage-method.md`）。
> 本轮为盘点轮，方法在真卡测试执行时生效。

## 1. 测试对象与算子面

- 对象：`apex-mars`（NVIDIA apex 适配版）构建产出的 wheel（12 扩展 .so，
  `--cpp_ext --cuda_ext`；Mars HTHPCC 栈，cu-bridge 编译链，GCC ≤ 9.4）。
- 算子面：FusedLayerNorm / FusedRMSNorm / FusedDense / 融合 MLP 与权重梯度 /
  scaled masked softmax 族 / rotary embedding / SyncBatchNorm / FusedAdam / FusedSGD。

## 2. 测试命令与判据

| 项 | 命令 | 判过标准（AGENTS.md 历史口径） |
|---|---|---|
| 功能验证 | `CUDA_VISIBLE_DEVICES=0 python test_apex_mars.py` | **6/6 全通过** |

逐项判过标准（历史实测值见 README §3 表）：

| 项目 | 判过标准 |
|---|---|
| FusedLayerNorm 前向 fp16 / 反向 fp16 / 前向 fp32 | < 2e-2 / 梯度有限且 < 5e-2 / < 1e-4 |
| FusedRMSNorm 前向 fp16 | < 2e-2 |
| FusedAdam vs torch.optim.Adam（20 步） | 参数 max\|diff\| < 1e-3 |
| FusedSGD vs torch.optim.SGD（20 步） | 参数 max\|diff\| < 1e-4 |

判读规则：
- **主口径 = 6/6**；任一判过标准未达即回归（历史余量充足：如 FusedAdam 实测 4.8e-7
  vs 门槛 1e-3）；
- 参考基线 = 原生 torch 实现（F.layer_norm / torch.optim.Adam / SGD）与 fp32 精确参考；
- 已知缺口不计入测试面：group_norm_cuda / fast_layer_norm（工具链 `'l'` 寄存器约束
  不支持）、grouped_gemm / fused_swiglu（源码范围外）、syncbn 功能验证（需多卡分布式，
  本轮口径不含）。

## 3. 与 torch 模板口径的对应

| torch 模板状态 | 本项目映射 |
|---|---|
| pass | 验证项达判过标准 |
| unsupported（预期行为） | group_norm_cuda / fast_layer_norm 未纳入（工具链约束，AGENTS.md 已知边界 1）；syncbn 多卡验证不在口径 |
| error（非缺口定性） | 无预期项；出现即逐条列 `results/` 复核 |
| skip | 无预期项 |
| poison | 无已知项；出现即隔离记录 |

## 4. 环境

- Mars GPU 真机，HPCC SDK 3.10.2.6；单卡（`CUDA_VISIBLE_DEVICES=0`）。
- Python 环境：**无专属 venv**——测试前需构建 wheel 并安装到目标环境；构建关键 env：
  `APEX_TORCH_LOCATION`（torch 包目录）、`HPCC_PATH`/`CUDA_HOME`（cu-bridge）、GCC ≤ 9.4。
- 运行注意：`LD_LIBRARY_PATH` 含 SDK `lib`/`htgpu_llvm/lib`/`ompi/lib` + venv 内
  `torch/lib`（脚本自动推导 venv 的 torch/lib）。
- 验证脚本来源：`apex-mars` 源码仓根 `test_apex_mars.py`（`REPO_DIR` 指定）。

## 5. 产物落盘

- `results/<日期>/apex.jsonl`（整轮一行 + 判过项明细 grep 提取）；
- `logs/<日期>/test_apex_mars-*.log`（完整运行日志）；
- 6 项逐条 PASS/FAIL 与实测差值从日志提取入汇总，README 顶部倒序补结论。
