# fast-hadamard-transform 测试结论

fast-hadamard-transform（Dao-AILab fast Walsh–Hadamard 变换 CUDA 扩展）测试记录，
**倒序排列（最新测试日期在前）**。
测试方法与环境详见 `process/method.md`；原始数据与汇总见 `results/`；运行日志见 `logs/`。

## 测试状态

| 轮次 | 日期 | 状态 |
|---|---|---|
| 真卡算子测试（本 OPS 轮） | — | **待测**（本轮仅盘点，复现脚本已就绪） |
| 历史验证（移植期，AGENTS.md 记录） | 移植期真卡实测 | **51 passed**（scipy 参考全 dtype/维度对拍，无已知限制） |

## 结论（2026-12-19 实测）

**结果**：51/51 passed（前向/反向 Walsh–Hadamard，维度 1…32768，fp32/fp16/bf16，scipy 参考）。

**结论**：全部通过，无已知限制。

覆盖率、支持清单与不支持清单详见 `results/2026-12-19/summary.md`；运行日志见 `logs/2026-12-19/`；复现脚本 `code/run_tests.sh`。

## 盘点（2026-12-19，未产生测试结论）

> 事实来源：`fast-hadamard-transform-mars` 仓库 `AGENTS.md`（main 分支，
> 2026-12-19 拉取）。

### 1. 项目定位

Dao-AILab [fast-hadamard-transform](https://github.com/Dao-AILab/fast-hadamard-transform)
**v1.1.0**——快速 Walsh–Hadamard 变换 CUDA 扩展（纯 CUDA extension、无厂商分叉），经
cu-bridge（`nvcc`→`cucc`→`htcc`）在 Mars GPU（Mars HTHPCC 栈）编译运行。
Mars 版本标识：`fast-hadamard-transform1.1.0-hpcc3.10.2.6`。

- **对应移植仓库**：`fast-hadamard-transform-mars`

### 2. 算子面盘点

- **`fast_hadamard_transform` CUDA 扩展**：前向/反向 Hadamard 变换 kernel；
  支持维度 1…32768（2 的幂），dtype 覆盖 float32 / float16 / bfloat16。
- 构建口径：`FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE` 强制本地源码构建
  （离线机必须，否则 setup.py 会尝试下载预编译 wheel 而失败）。

### 3. 测试命令与期望结果

| 项 | 命令 | 期望（历史验证，AGENTS.md） |
|---|---|---|
| 算子测试套件 | `pytest tests/ -q` | **51 passed** |
| 精度判据 | vs scipy 参考（前向/反向） | 全 dtype（fp32/fp16/bf16）、维度 1…32768 一致 |

依赖说明：`scipy` 仅为测试参考依赖（编译产物本身不需要）；测试环境需预装。
复现脚本：`code/run_tests.sh`（含 scipy 存在性检查）。

### 4. 已知限制 / 不支持项

- **无已知限制**（AGENTS.md 原文口径：「no known limitations」）。

### 5. 真卡机环境（2026-12-19 现状）

- **无专属 venv**：已产出 `fast-hadamard-wheels/`（预编译 wheel 目录），测试前需将
  wheel 安装到目标 Python 环境；测试套件来自 `fast-hadamard-transform-mars` 源码仓
  （`tests/`）。
- 硬件：Mars GPU 真机（HPCC SDK 3.10.2.6）；历史验证口径为单卡。
- 运行库路径：`LD_LIBRARY_PATH` 需含 SDK 的 `ompi/lib`、`lib`、`lib64`。

### 6. 目录约定

- `code/run_tests.sh`——复现脚本（env 变量口径，无 IP/凭据）；
- `process/method.md`——测试方法简述（算子面、判据、与 torch 模板口径对应）；
- `results/<YYYY-MM-DD>/`、`logs/<YYYY-MM-DD>/`——每轮测试产物（当前为空，仅 `.gitkeep`）。

## 免责声明

本目录内容为 Mars HTHPCC 平台测试记录，按"现状"提供，不作任何明示或默示担保。
问题反馈与联系：labelnet@foxmail.com。
