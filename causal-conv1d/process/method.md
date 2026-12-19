# causal-conv1d 测试方法

> 对齐 mars-hpcc-ops 约定（见 `../../README.md`；口径基准：`../../torch/process/op-coverage-method.md`）。
> 本轮为盘点轮，方法在真卡测试执行时生效。

## 1. 测试对象与算子面

- 对象：`causal-conv1d-mars`（上游 Dao-AILab causal-conv1d v1.7.0）产出的
  `causal_conv1d` CUDA 扩展 wheel（Mars HTHPCC 栈，cu-bridge 编译链）。
- 算子面：`causal_conv1d_{fwd,bwd,update}`（含 varlen 变体）；输出面 forward / `dx` /
  `dbias` / `dweight`。

## 2. 测试命令与判据

| 项 | 命令 | 判过标准（AGENTS.md 历史口径） |
|---|---|---|
| 算子套件 | `pytest tests/test_causal_conv1d.py -q` | 历史基线：9404 passed / 81 failed / 3888 skipped |
| 精度 | 套件内置 vs PyTorch 参考 | forward/`dx`/`dbias` `<1e-6`；varlen `dweight` 已知 ~2e-3（81 failed 全部为此） |

判读规则：
- 81 个 varlen `dweight` failed 为**已知平台精度限制**（非本轮新增缺陷）；复测时该数字
  应保持一致，出现新增 failed 才视为回归；
- 3888 skipped 为上游测试自身的条件跳过（dtype/shape 门控），不计缺口；
- 若环境缺 `causal_conv1d`（未装 wheel），脚本会在收集阶段报错——先装
  `causal-conv1d-wheels/` 中 wheel 再跑。

## 3. 与 torch 模板口径的对应

| torch 模板状态 | 本项目映射 |
|---|---|
| pass | pytest PASS |
| unsupported（预期行为） | 无（本项目无预期不支持项；FP8 类门控不适用） |
| error（合成输入局限，非缺口定性） | varlen `dweight` 精度 failed（平台数值行为，逐条列 `results/` 供复核） |
| skip | pytest skipped（上游条件跳过） |
| poison | 段错误/卡死 → 单独隔离记录（上游套件无已知 poison 项） |

## 4. 环境

- Mars GPU 真机，HPCC SDK 3.10.2.6；单卡执行（`CUDA_VISIBLE_DEVICES=0`）。
- Python 环境：无专属 venv——wheel 装到哪个环境就在哪个环境跑（`VENV`/`PYTHON` env 指定）；
  `LD_LIBRARY_PATH` 含 SDK `ompi/lib`、`lib`、`lib64`。
- 测试套件来源：`causal-conv1d-mars` 源码仓 `tests/`（`REPO_DIR` 指定）。

## 5. 产物落盘

- `results/<日期>/junit.xml` + `causal-conv1d.jsonl`（逐用例）；
- `logs/<日期>/pytest-<日期>.log`（完整运行日志）；
- 结论行（passed/failed/skipped 计数）追加到 `results/<日期>/` 汇总，README 顶部倒序补结论。
