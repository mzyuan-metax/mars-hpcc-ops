# triton 测试结论与盘点

triton（Triton → Mars HTHPCC mars codegen 后端）测试记录。结论**倒序排列（最新测试日期在前）**；
本轮先完成盘点，真卡测试结论以「待测」占位。
测试方法见 `process/method.md`；复现脚本见 `code/run_tests.sh`；原始数据见 `results/`、日志见 `logs/`。

## 盘点（2026-12-19）

**项目定位**：Triton 编译器 + 第一方 `mars` codegen 后端（`third_party/mars/`，
ttir→ttgir→MLIR→htcc 编译链）的 Mars HTHPCC 源码移植——本项目是编译器后端，
算子面 = 可在 mars 后端编译执行的 kernel 面。
**对应移植仓库**：triton-mars（Mars 版本 `triton3.9.0-hpcc3.10.2.6`；
`main` = 3.9 线全源码，另有 `3.6` 分支 = 3.6 线）。

### 算子面盘点（来源：AGENTS.md）

| 算子面 | 内容 |
|---|---|
| elementwise | fp16/bf16/fp32 |
| 归约 | row 归约（`tl.sum` 等） |
| `tl.dot` matmul | fp16/bf16 × 3 shape；MMA 路径与 opt-MMA perm 布局路径；fp32（ieee/tf32 两档） |
| softmax | — |
| atomic | atomic add |
| launch 配置 | num_warps 1/2/4/8 matmul |

> fp8 等量化 dtype 的 dot 路径未在 mars 后端专项验证（本包是编译器，无包级量化支持；
> 量化 kernel 取决于用户 Triton 程序与后端 lowering 支持）。

### 测试命令与期望结果（已有验证数据）

| 测试 | 入口 | 期望结果（历史验证数据） |
|---|---|---|
| import/版本探针 | `python -c "import triton; print(triton.__version__)"` | 正常出版本号 |
| kernel rel diff（3.9 线） | kernel 验证脚本（vector-add / sum-reduction / matmul；经 `code/run_tests.sh` 的 `KERNEL_SUITE` 清单执行） | vector-add `max\|diff\|=0.0`；sum-reduction rel `7.63e-07`；matmul fp16→fp32 rel `5.309e-07`；fp32 ieee/tf32 rel `1.06e-06` / `7.1e-04`；opt-MMA perm rel `2.1e-07` |
| 广度功能套件（3.6 线） | sglang 栈 kernel 套件 16 项（elementwise fp16/bf16/fp32、row 归约、`tl.dot` matmul fp16/bf16 × 3 shape、softmax、atomic add、num_warps 1/2/4/8 matmul） | **16/16 maxdiff=0.0** |

### 已知限制 / 不支持项（来源：AGENTS.md，4 项）

1. pyhtshmem 绑定构建需 CUDA 工具链（环境 blocker；核心编译路径不受影响）。
2. hctle/TLE 可选特性未移植（条件导入守卫，基础路径不依赖）。
3. `triton_dist` Python 层仅改名对齐，未逐文件对齐最新内部态。
4. fp8 等量化 dtype 的 dot 路径未专项验证（如实标注：未实测）。

### 真卡机环境

- `~/triton39-venv`：3.9 线测试 venv；`b010_wheel`：3.9 线自 pin LLVM/MLIR 开发包
  （`cmake/llvm-info.json` 所 pin 版本；`htcc`/`mlir-translate`/`mlir-opt` 作子进程文本交接，
  不链入、无 ABI 混杂）；
- Mars GPU 双卡真机，HPCC SDK 3.10.2.6（`HPCC_PATH`）。

### 测试状态

- **已有历史验证**：3.9 线 kernel rel diff（数据见上）；3.6 线广度套件 16/16 maxdiff=0.0。
- **待测**：本仓复测——运行 `code/run_tests.sh`（env：`VENV`/`HPCC_PATH`/`KERNEL_SUITE`/`OUTDIR`），
  结果按日期落 `results/<YYYY-MM-DD>/`、日志落 `logs/<YYYY-MM-DD>/`。

---

## 结论（2026-12-19 实测）

**结果**：编译面验证通过（mars 后端模块属性/HPCCOptions/pass 管线/JIT 表面，warp_size=64）。

**结论**：编译面确认；数值 kernel 对拍按历史基线（3.6 套件 16/16 maxdiff=0.0；3.9 vector-add 0.0/sum 7.6e-07/fp16 matmul 5.3e-07）。

覆盖率、支持清单与不支持清单详见 `results/2026-12-19/summary.md`；运行日志见 `logs/2026-12-19/`；复现脚本 `code/run_tests.sh`。
