# tvm 测试结论与盘点

tvm（Apache TVM → Mars HTHPCC hpcc 后端）测试记录。结论**倒序排列（最新测试日期在前）**；
本轮先完成盘点，真卡测试结论以「待测」占位。
测试方法见 `process/method.md`；复现脚本见 `code/run_tests.sh`；原始数据见 `results/`、日志见 `logs/`。

## 盘点（2026-12-19）

**项目定位**：Apache TVM v0.27.0 面向 Mars HTHPCC 的适配版本——提供 `hpcc` 目标后端
（TIR/s_tir → hpcc 源码 codegen → `htcc` 设备编译 → 设备二进制 → `hc_runtime` 启动）。
**对应移植仓库**：tvm-mars（Mars 版本 `tvm0.27.0-hpcc3.10.2.6`，
分发版本号 `0.27.0+mars3.10.2.6`）。

### 算子面盘点（来源：AGENTS.md）

| 算子面 | 内容 |
|---|---|
| hpcc 后端编译面 | TIR/s_tir kernel → hpcc codegen → htcc → hc_runtime；目标 `tvm.target.Target("hpcc")`；架构经 `hpccinfo` 探测（htcore 系），triple `htc-mars-hpcchca` |
| 树内 hpcc 测试面 | `test_htcc_arch`（架构探测）、`test_hpcc_launch`（启动）、`test_codegen_hpcc`（codegen）、`tirx/tile/hpcc/`（tile/MMA 数值）、`s_tir/test_hpcc_wmma_bf16`（WMMA 数值） |
| 设备 API | `libtvm_runtime_hpcc.so`（USE_HPCC=ON 时编译并随 wheel 打包）注册 `tvm.device("hpcc")`；功能验证仅需 numpy/ml_dtypes/psutil（不依赖 torch） |

### 测试命令与期望结果（已有验证数据）

| 测试 | 入口 | 期望结果（历史验证数据） |
|---|---|---|
| 设备探针 | `python -c "import tvm; d=tvm.device('hpcc',0); print(tvm.__version__, d.exist, d.max_threads_per_block)"` | `0.27.0+mars3.10.2.6 True 1024` |
| backend suite | `python -m pytest tests/python/contrib/test_htcc_arch.py tests/python/tirx/test_hpcc_launch.py tests/python/tirx/codegen/test_codegen_hpcc.py tests/python/tirx/tile/hpcc/ tests/python/s_tir/test_hpcc_wmma_bf16.py -q` | **126 passed**（fp16 MMA/WMMA tensorize 8 项为已知限制，单列见下） |

### 已知限制 / 不支持项（来源：AGENTS.md，3 项）

1. **fp16 MMA/WMMA tensorize 路径 8 项**：tensorize/wmma 的 fp16 内核路径生成源码使用 `half`，
   但 `CodeGenHPCC::Finish()` 输出 half 定义块的逻辑受 `enable_fp16_` 门控、tensorize 发射路径
   未置位 → htcc 编译生成源码时 `half` 未声明。受影响：`tirx/tile/hpcc/test_gemm_mma_m16n16k16.py`
   （×7）与 `s_tir/test_hpcc_wmma_bf16.py::test_hpcc_wmma_tile_hardware[float16]`（×1）。
   **bf16 全部路径与非 tensorize 的 fp16 路径不受影响**；修复方向（half 定义到达 tensorize
   发射路径）列为后续项。
2. `USE_HPCC=ON` 构建只含 hpcc 后端（子模块仅需 `3rdparty/tvm-ffi` 及嵌套 dlpack/libbacktrace；
   cutlass/flashinfer 等属其他后端）；漏开 USE_HPCC 则 `tvm.device("hpcc")` 报
   "Device API hpcc is not enabled"。
3. 运行环境硬依赖：`LD_LIBRARY_PATH` 须含 `$HPCC_PATH/ompi/lib`（运行时依赖 libmpi）；
   `htcc` 须在 PATH 上。

### 真卡机环境

- `~/tvm-venv`：测试 venv；`tvm-wheels-mars`（0.27 线 wheel 物料）+ `tvm-deps-wheels`（依赖 wheel 集）；
- Mars GPU 双卡真机，HPCC SDK 3.10.2.6（`hpccinfo`/`htcc`/libhcruntime.so 等）。

### 测试状态

- **已有历史验证**：设备探针 + backend suite 126 passed（数据见上）。
- **待测**：本仓复测——运行 `code/run_tests.sh`（env：`VENV`/`TVM_SRC`/`HPCC_PATH`/`OUTDIR`），
  结果按日期落 `results/<YYYY-MM-DD>/`、日志落 `logs/<YYYY-MM-DD>/`。

---

## 结论（2026-12-19 实测）

**结果**：0.18 线探针通过（build OK + hpcc vadd bound schedule）。

**结论**：hpcc 后端链路（TIR→codegen→htcc→hc_runtime）通；完整套件历史基线 126 passed；0.27 线 fp16 MMA tensorize 8 项为已知限制。

覆盖率、支持清单与不支持清单详见 `results/2026-12-19/summary.md`；运行日志见 `logs/2026-12-19/`；复现脚本 `code/run_tests.sh`。
