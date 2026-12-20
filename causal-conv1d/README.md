# causal-conv1d 测试结论

causal-conv1d（Dao-AILab causal-conv1d 因果卷积 CUDA 扩展，Mamba 等模型的 conv 前端）
测试记录，**倒序排列（最新测试日期在前）**。
测试方法与环境详见 `process/method.md`；原始数据与汇总见 `results/`；运行日志见 `logs/`。

## 测试状态

| 轮次 | 日期 | 状态 |
|---|---|---|
| 真卡算子测试（本 OPS 轮） | — | **待测**（本轮仅盘点，复现脚本已就绪） |
| 历史验证（移植期，AGENTS.md 记录） | 移植期真卡实测 | **9404 passed**（另有 81 failed / 3888 skipped，见「已知限制」） |

## 结论（2026-12-20 实测）

**结果**：causal_conv1d 全测试面 **9404 passed / 81 failed / 3888 skipped**（70s）。

**结论**：fwd/bwd/update 全 dtype/形状通过；81 failed 全部为 varlen dweight 已知精度限制（梯度 ~2e-3 超 atol=1e-3，AGENTS.md 记载），非新增缺陷；与历史基线（9404 passed）一致。详见 `results/2026-12-20/summary.md`；日志 `logs/2026-12-20/`；复现 `code/run_tests.sh`。

---

## 盘点（2026-12-19，未产生测试结论）

> 事实来源：`causal-conv1d-mars` 仓库 `AGENTS.md`（main 分支，2026-12-19 拉取）。

### 1. 项目定位

Dao-AILab [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) **v1.7.0**——因果一维卷积
CUDA 扩展（Mamba/SSM 类模型的 conv 前端），纯 CUDA extension、无厂商分叉，经 cu-bridge
（`nvcc`→`cucc`→`htcc`）在 Mars GPU（Mars HTHPCC 栈）编译运行。
Mars 版本标识：`causal-conv1d1.7.0-hpcc3.10.2.6`。

- **对应移植仓库**：`causal-conv1d-mars`

### 2. 算子面盘点

- **CUDA 扩展 `causal_conv1d`**（`causal_conv1d_cuda` 模块）：
  - `causal_conv1d_fwd` / `causal_conv1d_bwd` / `causal_conv1d_update`（含 varlen 变体）；
  - 前向输出、输入梯度 `dx`、bias 梯度 `dbias`、weight 梯度 `dweight` 四条输出面。
- **Python 封装**（1.6+ 预分配输出约定的兼容层）：
  `causal_conv1d.cpp_functions.causal_conv1d_{fwd,bwd,update}_function`
  （mamba-ssm 的 `MambaInnerFn` 融合路径即经此封装调用）。
- 构建口径：`CAUSAL_CONV1D_FORCE_BUILD=TRUE` 强制本地源码构建（离线机必须，否则
  setup.py 会尝试从 GitHub 拉预编译 wheel 而失败）。

### 3. 测试命令与期望结果

| 项 | 命令 | 期望（历史验证，AGENTS.md） |
|---|---|---|
| 算子测试套件 | `pytest tests/test_causal_conv1d.py -q` | **9404 passed**、81 failed、3888 skipped |
| 精度判据 | forward / `dx` / `dbias` vs PyTorch 参考 | `<1e-6`（历史实测达标） |

说明：81 个 failed **全部**为 `test_causal_conv1d_varlen` 的 `dweight` 精度项
（见「已知限制」第 1 条），非功能缺失。复现脚本：`code/run_tests.sh`。

### 4. 已知限制 / 不支持项

1. **varlen weight 梯度（`dweight`）精度**：varlen 反向的 `dweight` 与参考最大绝对差
   ~`2e-3`，在小幅值权重元素上超出测试 `atol=1e-3`（81 个 failed 全部为此项）。
   `forward`/`dx`/`dbias` 不受影响（`<1e-6`），非 varlen 反向通过。疑似来源：
   `--use_fast_math` 在 varlen 归约中的累加误差或 64-lane 归约次序；跟进方向为
   检查 varlen 反向 `dweight` 累加（必要时对该 kernel 关闭 `--use_fast_math`）。
2. 除上述精度项外无功能性不支持项。

### 5. 真卡机环境（2026-12-19 现状）

- **无专属 venv**：已产出 `causal-conv1d-wheels/`（预编译 wheel 目录），测试前需将
  wheel 安装到目标 Python 环境；测试套件来自 `causal-conv1d-mars` 源码仓（`tests/`）。
- 硬件：Mars GPU 真机（HPCC SDK 3.10.2.6）；历史验证口径为单卡（`CUDA_VISIBLE_DEVICES=0`）。
- 运行库路径：`LD_LIBRARY_PATH` 需含 SDK 的 `ompi/lib`、`lib`、`lib64`。

### 6. 目录约定

- `code/run_tests.sh`——复现脚本（env 变量口径，无 IP/凭据）；
- `process/method.md`——测试方法简述（算子面、判据、与 torch 模板口径对应）；
- `results/<YYYY-MM-DD>/`、`logs/<YYYY-MM-DD>/`——每轮测试产物（当前为空，仅 `.gitkeep`）。

## 免责声明

本目录内容为 Mars HTHPCC 平台测试记录，按"现状"提供，不作任何明示或默示担保。
问题反馈与联系：labelnet@foxmail.com。
