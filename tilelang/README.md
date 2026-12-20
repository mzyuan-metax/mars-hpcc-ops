# tilelang 测试结论与盘点

tilelang（TileLang → Mars HTHPCC hpcc 后端）测试记录。结论**倒序排列（最新测试日期在前）**；
本轮先完成盘点，真卡测试结论以「待测」占位。
测试方法见 `process/method.md`；复现脚本见 `code/run_tests.sh`；原始数据见 `results/`、日志见 `logs/`。

## 盘点（2026-12-19）

**项目定位**：TileLang 0.1.13 面向 Mars HTHPCC 的适配版本——提供 `tilelang.hpcc` 后端：
TileLang DSL → TVM TIR → HPCC 设备代码，经 HPCC SDK 工具链（`htcc`）编译为 Mars GPU kernel
（编译链口径：`htcc` + `hc_runtime`/libhcruntime.so）。
**对应移植仓库**：tilelang-mars（Mars 版本 `tilelang0.1.13-hpcc3.10.2.6`；
分发版本写在 `VERSION` 文件：`0.1.13+mars3.10.2.6`）。

### 算子面盘点（来源：AGENTS.md）

| 面 | 内容 |
|---|---|
| hpcc 后端编译面 | TileLang DSL kernel → TVM TIR → hpcc 设备代码（triple 固定 `htc-mars-hpcchca`；mcpu 经 `hpccinfo` 探测，htcore 系）；编译器封装 `tilelang/contrib/htcc.py`，运行时编译后端 `hcrtc` |
| 历史验证算子面 | 二元算术/归约算子套件（经配对 tileops-mars `test_binary_arith` + `test_argreduce` 支撑） |
| 上游测试面 | `testing/python/`（pytest）；hpcc 相关用例按白名单机制管理 |
| 设备属性 | `libhcruntime.so` 的 `hcDeviceGetAttribute`（`tilelang/carver/arch/driver/hpcc_driver.py`） |

### 测试命令与期望结果（已有验证数据）

| 测试 | 入口 | 期望结果（历史验证数据） |
|---|---|---|
| import 冒烟 | `LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:... python -c "import tilelang; import tilelang.hpcc; print(tilelang.__version__)"` | 出版本号（运行依赖 `libmpi.so.40`） |
| 最小 kernel 冒烟 | `tvm.target.Target({"kind": "hpcc", ...})` 编译 gemm/matmul kernel 并运行 | 对 torch 参考精度内 |
| 算子套件（配对 tileops） | tileops 树内 `python -m pytest tests/ops/test_binary_arith.py tests/ops/test_argreduce.py -q` | **271 passed** / 1 xfailed / 1 xpassed |

### 已知限制 / 不支持项（来源：AGENTS.md，4 项）

1. **量化 kernel 未专项验证/未基准**（如实标注）。
2. `USE_HPCC` 构建不含 cuda/rocm 后端能力（`have_tma`/`have_pdl` 等探测函数按 hpcc 语义返回）。
3. 预编译 `+hpcc` wheel 与本公开源码树存在 backend 注册重构差异（SDK 随附 wheel 出自更晚内部态，
   用 `backend.py` 重构；本树用 `codegen.py` 的 `register_device_codegen("hpcc", ...)` 机制）；
   对照行为以本树源码为准，**勿**从预编译 wheel 回填。
4. z3（`USE_PYPI_Z3`）用于 TileLang 优化期；构建环境需能取到 z3-solver wheel。

### 真卡机环境

- `~/tl-build-venv`：构建/测试 venv；`tilelang-wheels` + `tilelang-wheels-extra`：wheel 物料
  （运行期依赖：torch mars 版、apache-tvm-ffi 配对 0.1.11+、cloudpickle、ml-dtypes、numpy、
  z3-solver、torch-c-dlpack-ext 等）；
- `LD_LIBRARY_PATH` 须含 `$HPCC_PATH/ompi/lib`（`libmpi.so.40`）；HPCC SDK 3.10.2.6；Mars GPU 双卡。

### 测试状态

- **已有历史验证**：算子套件 271 passed / 1 xfailed / 1 xpassed（数据见上）；2026-12-20 经 tileops 套件复测确认同一结果（tilelang hpcc 后端 → htcc → Mars GPU 全链路，见 `../tileops/results/2026-12-20/summary.md`）。
- **待测**：本仓复测——运行 `code/run_tests.sh`（env：`VENV`/`TILEOPS_SRC`/`HPCC_PATH`/`OUTDIR`），
  结果按日期落 `results/<YYYY-MM-DD>/`、日志落 `logs/<YYYY-MM-DD>/`。
