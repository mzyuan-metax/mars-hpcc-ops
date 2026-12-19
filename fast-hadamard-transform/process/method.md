# fast-hadamard-transform 测试方法

> 对齐 mars-hpcc-ops 约定（见 `../../README.md`；口径基准：`../../torch/process/op-coverage-method.md`）。
> 本轮为盘点轮，方法在真卡测试执行时生效。

## 1. 测试对象与算子面

- 对象：`fast-hadamard-transform-mars`（上游 Dao-AILab fast-hadamard-transform v1.1.0）
  产出的 `fast_hadamard_transform` CUDA 扩展 wheel（Mars HTHPCC 栈，cu-bridge 编译链）。
- 算子面：前向/反向 Walsh–Hadamard 变换；维度 1…32768；dtype fp32/fp16/bf16。

## 2. 测试命令与判据

| 项 | 命令 | 判过标准（AGENTS.md 历史口径） |
|---|---|---|
| 算子套件 | `pytest tests/ -q` | 历史基线：**51 passed**（0 failed 为预期） |
| 精度 | 套件内置 vs scipy 参考（前向/反向） | 全 dtype × 全维度通过即判过 |

依赖说明：`scipy` 是测试参考依赖（`pip install scipy`），编译产物本身不需要；
脚本在 scipy 缺失时给出 WARNING 并继续（收集阶段会体现为 failed）。

## 3. 与 torch 模板口径的对应

| torch 模板状态 | 本项目映射 |
|---|---|
| pass | pytest PASS |
| unsupported（预期行为） | 无（AGENTS.md 口径：无已知限制） |
| error（非缺口定性） | 无预期项；出现即回归，逐条列 `results/` 复核 |
| skip | 无预期项 |
| poison | 段错误/卡死 → 单独隔离记录（无已知 poison 项） |

## 4. 环境

- Mars GPU 真机，HPCC SDK 3.10.2.6；单卡执行（`CUDA_VISIBLE_DEVICES=0`）。
- Python 环境：无专属 venv——wheel 装到哪个环境就在哪个环境跑（`VENV`/`PYTHON` env 指定）；
  `LD_LIBRARY_PATH` 含 SDK `ompi/lib`、`lib`、`lib64`。
- 测试套件来源：`fast-hadamard-transform-mars` 源码仓 `tests/`（`REPO_DIR` 指定）。

## 5. 产物落盘

- `results/<日期>/junit.xml` + `fast-hadamard-transform.jsonl`（逐用例）；
- `logs/<日期>/pytest-<日期>.log`（完整运行日志）；
- 汇总计数追加到 `results/<日期>/`，README 顶部倒序补结论。
