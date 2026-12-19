# tvm-ffi 测试结论与盘点

tvm-ffi（Apache TVM FFI → Mars HTHPCC hpcc 设备类型）测试记录。结论**倒序排列（最新测试日期在前）**；
本轮先完成盘点，真卡测试结论以「待测」占位。
测试方法见 `process/method.md`；复现脚本见 `code/run_tests.sh`；原始数据见 `results/`、日志见 `logs/`。

## 盘点（2026-12-19）

**项目定位**：Apache TVM FFI（TVM 生态的 Python/C++ FFI 与 DLPack 张量交换层）v0.1.11 的
Mars HTHPCC 移植——新增一等 `hpcc` 设备类型，使 TVM FFI / DLPack 层能够表示与交换 Mars GPU 张量。
**对应移植仓库**：tvm-ffi-mars（Mars 版本 `tvm-ffi0.1.11-hpcc3.10.2.6`，abi3 wheel；
上游 apache/tvm-ffi 无厂商 fork，直接取上游源码 + hpcc 设备类型注入式适配）。

### 算子面盘点（来源：AGENTS.md）

| 面 | 内容 |
|---|---|
| hpcc 设备类型（注入式） | `kDLHPCC=19` / `kDLHPCCHost=20` 经 CMake 幂等 hook 注入 `3rdparty/dlpack/dlpack.h`（dlpack 子模块保持上游原样）；Python 侧 `device.pxi`/`base.pxi` 枚举与 `'hpcc'`/`'hpcc_host'` 名字映射 |
| C++ 侧适配 | `tensor.h`（`IsDirectAddressDevice` 认 hpcc）、`env_context.cc`（流 API `kDLCUDA`→`kDLHPCC` 重映射）、`extension.py`（移除 `-lcudart` 链接） |
| 边界 | FFI/DLPack 类型层，**不含任何计算 kernel、无量化路径**；dtype/量化能力由使用方（tilelang 等）在其 kernel 层决定 |
| 配对关系 | 与 tilelang 0.1.13 配对（其元数据要求 `apache-tvm-ffi >= 0.1.11, < 0.1.13`） |

### 测试命令与期望结果（已有验证数据）

| 测试 | 入口 | 期望结果（历史验证数据） |
|---|---|---|
| 设备构造 | `python -c "import tvm_ffi; print(tvm_ffi.Device('hpcc', 0))"` | ✅ `device(type='hpcc', index=0)` |
| 枚举映射 | `python -c "import tvm_ffi; print(tvm_ffi.DLDeviceType.kDLHPCC)"` | ✅ `<DLDeviceType.kDLHPCC: 19>` |
| 消费方配对 | tilelang 0.1.13 运行栈 import（本包作为其 FFI 底座） | 见 tilelang/tileops 条目 |

### 已知限制 / 不支持项（来源：AGENTS.md，3 项）

1. hpcc 设备类型为对上游 DLPack 的本地扩展（注入式，不改上游子模块），
   与上游 apache/tvm-ffi 的官方设备枚举**不互通**。
2. 流 API 将 `kDLCUDA` 重映射为 `kDLHPCC`（hpcc 栈无 CUDA 运行时语义）。
3. 本包为 FFI/DLPack 类型层，不含计算 kernel、无量化路径（不适用）。

### 真卡机环境

- `~/tvmffi-test-venv`：测试 venv；`tvm-ffi-wheels`：wheel 物料；
- 构建本身不需要 GPU（C++/Cython abi3 扩展）；HPCC SDK 3.10.2.6；
- 重建 wheel：无 git 元数据源码树须显式 `SETUPTOOLS_SCM_PRETEND_VERSION`（否则版本退化为 dev）。

### 测试状态

- **已有历史验证**：3 项探针通过（设备构造/枚举映射/消费方配对，数据见上）。
- **待测**：本仓复测——运行 `code/run_tests.sh`（env：`VENV`/`HPCC_PATH`/`OUTDIR`），
  结果按日期落 `results/<YYYY-MM-DD>/`、日志落 `logs/<YYYY-MM-DD>/`。

---

## 结论（2026-12-19 实测）

**结果**：导入通过（tvm_ffi 0.1.11+mars3.10.2.6）。

**结论**：FFI/DLPack 类型层加载正常；完整 Device/kDLHPCC 探针需仓内 harness（历史基线 3 项精确匹配）。

覆盖率、支持清单与不支持清单详见 `results/2026-12-19/summary.md`；运行日志见 `logs/2026-12-19/`；复现脚本 `code/run_tests.sh`。
