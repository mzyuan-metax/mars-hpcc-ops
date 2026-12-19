# sageattention 测试方法

> 对齐 mars-hpcc-ops 约定（见 `../../README.md`；口径基准：`../../torch/process/op-coverage-method.md`）。
> 本轮为盘点轮，方法在真卡测试执行时生效。

## 1. 测试对象与算子面

- 对象：`sageattention-mars`（上游 thu-ml/SageAttention v2.0.1）产出的 wheel
  （Mars HTHPCC 栈；Triton 量化器 + 原生重写内核，接口面与厂商参照一致）。
- 算子面：`sageattn`（INT8-QK + FP16-PV）、`sageattn_fp8`（设备门控）、4 原生绑定、
  `per_block_int8`/e4m3 量化器；`sageattn_varlen` 未实现（参照同，不计缺口）。

## 2. 测试命令与判据

| 轨 | 命令 | 判过标准（AGENTS.md 历史口径） |
|---|---|---|
| 轨 1 默认 | `python tests/test_sageattn.py` | **53/53 PASS**：vs 反量化精确参考 out ≤5e-3、LSE ≤2e-3；vs fp32 精确参考为信息项 |
| 轨 1 FP8 强制 | `SAGE_ATTN_FORCE_FP8=1 python tests/test_sageattn.py` | **54/54 PASS**：门 3e-2（bf16/fp8-PV 噪声级） |
| 轨 2 oracle | `bash tests/run_oracle_grid.sh` | 18 配置 vs 厂商参照（同 seed 同输入）：out/LSE ≤5e-3 + dtype 一致 |

判读规则：
- **主口径 = 轨 1（53/53、54/54）+ stderr 门禁（0 字节）**；轨 2 为厂商对照口径；
- 轨 2 在 Q 尺度自洽修复后为**有意偏离**（1/18，仅 Sq≤64 对齐）——判读以轨 1 为准，
  轨 2 偏离幅度须与 AGENTS.md §6「修复后复验」表一致（偏离完全且仅由 Q 尺度语义变更
  产生，双侧参考语义探针已归因）；
- 量化内禀误差（vs fp32 参考 ~0.1–0.6）为信息项，不作判过依据；
- FP8 默认门控拒绝（RuntimeError 设备门控）为**预期行为**，与参照逐字一致即 PASS。

## 3. 与 torch 模板口径的对应

| torch 模板状态 | 本项目映射 |
|---|---|
| pass | 轨 1/轨 2 配置 PASS |
| unsupported（预期行为） | FP8 设备门控拒绝（当前 Mars GPU，与参照一致）、`sageattn_varlen` NotImplementedError |
| error（非缺口定性） | 轨 2 修复后偏离（有意行为变更，归因证据在 AGENTS.md，逐配置列 `results/`） |
| skip | 无预期项 |
| poison | 无已知项；出现即隔离记录 |

## 4. 环境

- Mars GPU 真机，HPCC SDK 3.10.2.6（torch 2.13.0+mars、hcTriton 3.6）；单卡
  （`CUDA_VISIBLE_DEVICES=0`）。
- Python 环境：**venv-sage**（被测）/ **venv-sage-vendor**（轨 2 厂商参照）；隔离 venv
  经 `PYTHONPATH` 复用主 torch 环境 site-packages（脚本 `TORCH_SITE` env 控制，
  `NO_PYTHONPATH_BRIDGE=1` 可跳过）。
- 测试与 oracle 脚本来源：`sageattention-mars` 源码仓 `tests/`（`REPO_DIR` 指定）。

## 5. 产物落盘

- `results/<日期>/sageattention.jsonl`（每轨一行）+ `track1-*.stderr`（stderr 门禁证据）；
- `logs/<日期>/track1-default-*.log`、`track1-fp8-*.log`、`track2-oracle-*.log`、
  `summary-*.log`；
- 逐配置明细（PASS/FAIL 行）从日志提取入汇总，README 顶部倒序补结论。
