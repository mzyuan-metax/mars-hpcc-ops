# mamba-ssm 测试方法

> 对齐 mars-hpcc-ops 约定（见 `../../README.md`；口径基准：`../../torch/process/op-coverage-method.md`）。
> 本轮为盘点轮，方法在真卡测试执行时生效。

## 1. 测试对象与算子面

- 对象：`mamba-ssm-mars`（上游 state-spaces/mamba v2.2.4）产出的 wheel
  （Mars HTHPCC 栈，cu-bridge 编译链；版本线 `2.2.4+mars3.10.2.6torch2.13`）。
- 算子面：`selective_scan_cuda`（fwd/bwd）、MambaInnerFn 融合路径、Triton 算子
  （gated layer norm / selective_state_update / SSD 族）、Mamba/Mamba2 模块。

## 2. 测试命令与判据

| 项 | 命令 | 判过标准（AGENTS.md 历史口径） |
|---|---|---|
| selective_scan | `pytest tests/ops/test_selective_scan.py::test_selective_scan -q` | **12/12**（fp32，seqlen 128–4096） |
| 专项验证 | `python mars_verify.py` | **102/102 checks**（fwd+bwd 全档位、fp16/bf16 相对误差界、conv1d 对照、模块级） |
| 参考面（可选） | triton 套件 / test_ssd / test_generation / test_mamba_inner_fn | 580p+24s / 23p+1f / 2/2 / 8 边际（均已知口径） |

判读规则：
- **主口径 = 12/12 + 102/102**；两者任一掉数即回归；
- `test_mamba_inner_fn` 的 8 个边际 failed、test_ssd 的 1 个 bf16 边际 failed 为
  **已知平台数值限制**（hcBLAS GEMM 非确定性 + fast-math 累加放大，AGENTS.md §已知
  限制 1-3 有逐级隔离证据）——复测数字一致即非回归；
- 运行目录不得遮蔽已安装包（脚本经 mktemp 工作目录规避）；
- `LD_LIBRARY_PATH` 须含 SDK `ompi/lib`，否则 `import torch` 失败。

## 3. 与 torch 模板口径的对应

| torch 模板状态 | 本项目映射 |
|---|---|
| pass | pytest PASS / mars_verify check PASS |
| unsupported（预期行为） | 无 |
| error（非缺口定性） | mamba_inner_fn 边际 failed、SSD bf16 边际 failed、fp16/bf16 dA 相对误差（平台数值行为，AGENTS.md 有归因证据，逐条列 `results/` 供复核） |
| skip | triton 套件 24 skipped（上游条件跳过） |
| poison | 无已知项；出现即隔离记录 |

## 4. 环境

- Mars GPU 真机，HPCC SDK 3.10.2.6；单卡（`CUDA_VISIBLE_DEVICES=0`）。
- Python 环境：**venv-mamba**（隔离测试 venv，仅装被测 wheel）；主环境依赖
  torch 2.13.0+mars3.10.2.6、causal-conv1d 1.7.0、triton 3.6+mars 经 site 桥接可见
  （历史验证口径）。
- 测试套件与 `mars_verify.py` 来源：`mamba-ssm-mars` 源码仓（`REPO_DIR` 指定）。

## 5. 产物落盘

- `results/<日期>/junit-selective_scan.xml`（+ 参考面 junit）+ `mamba-ssm.jsonl`（逐用例）；
- `logs/<日期>/pytest-selective_scan-*.log`、`mars_verify-*.log`（完整日志）；
- 汇总计数追加到 `results/<日期>/`，README 顶部倒序补结论。
