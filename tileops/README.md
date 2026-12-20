# tileops 测试结论与盘点

tileops（TileOPs spec 驱动算子库 → Mars HTHPCC）测试记录。结论**倒序排列（最新测试日期在前）**；
本轮先完成盘点，真卡测试结论以「待测」占位。
测试方法见 `process/method.md`；复现脚本见 `code/run_tests.sh`；原始数据见 `results/`、日志见 `logs/`。

## 盘点（2026-12-19）

**项目定位**：TileOPs 0.1.0——spec 驱动的 LLM 算子库（YAML spec + 测试 + roofline 基准）；
运行栈：TileOPs → **tilelang hpcc 后端**（pin `tilelang==0.1.13+mars3.10.2.6`，即 tilelang-mars
源码构建）→ HPCC SDK 工具链（`htcc`）→ Mars GPU。
**对应移植仓库**：tileops-mars（Mars 版本 `tileops0.1.0-hpcc3.10.2.6`；
分发版本号 `0.1.0+mars3.10.2.6` = `pyproject.toml` setuptools_scm fallback_version）。

### 算子面盘点（来源：AGENTS.md）

| 面 | 内容 |
|---|---|
| spec 算子库 | binary arithmetic（`tests/ops/test_binary_arith.py`）与归约（`tests/ops/test_argreduce.py`）算子套件——历史真卡验证面 |
| attention 类 workload | 测试另需 `einops`（测试依赖） |
| roofline 基准 | 性能面（不在本轮功能口径内） |
| 运行栈 | 强依赖 tilelang-mars 与配对 apache-tvm-ffi；版本错配会引发 JIT/ABI 问题 |

### 测试命令与期望结果（已有验证数据）

| 测试 | 入口 | 期望结果（历史验证数据） |
|---|---|---|
| 算子套件 | `python -m pytest tests/ops/test_binary_arith.py tests/ops/test_argreduce.py -q`（tileops 树内） | **271 passed** / 1 xfailed / 1 xpassed |
| JIT 缓存隔离 | pytest 前置 `TILELANG_CACHE_DIR=<per-build cache>` | 避免跨构建串扰（缺省共用 `~/.tilelang/cache`） |

### 已知限制 / 不支持项（来源：AGENTS.md，3 项）

1. **量化算子未专项验证/未基准**（如实标注）。
2. 运行栈强依赖 tilelang-mars 与配对 `apache-tvm-ffi`，版本错配会引发 JIT/ABI 问题。
3. 调优（autotune）类 full 档用例依赖调优结果磁盘缓存，首跑/换构建时行为见
   `tests/xfail_whitelist.py` 白名单机制。

### 真卡机环境

- `~/tileops-venv`：配对 `tilelang==0.1.13+mars` 的测试 venv（Python 3.12；torch mars 版，
  设备以 `cuda` 类型呈现；离线 `--no-index --find-links` 安装；本仓 editable
  `--no-deps --no-build-isolation`）；
- `LD_LIBRARY_PATH` 须含 `$HPCC_PATH/ompi/lib`（tilelang 依赖 `libmpi.so.40`）；HPCC SDK 3.10.2.6；
  Mars GPU 双卡（多项目共享，跑前 `ht-smi` 确认空闲）。

### 测试状态

- **已有历史验证**：271 passed / 1 xfailed / 1 xpassed（数据见上）。
- **待测**：本仓复测——运行 `code/run_tests.sh`（env：`VENV`/`TILEOPS_SRC`/`HPCC_PATH`/`OUTDIR`），
  结果按日期落 `results/<YYYY-MM-DD>/`、日志落 `logs/<YYYY-MM-DD>/`。

---

## 结论（2026-12-19 实测）

**结果**：binary_arith + argreduce **271 passed / 1 xfailed / 1 xpassed**（7:42，经 tilelang hpcc 后端 → htcc → Mars GPU 全链路）。

**结论**：与历史基线（271/1/1）一致，spec 驱动算子库全过。此前一轮「挂起」系误判——实为 tilelang→htcc 编译 271 个 kernel 耗时（约 8 分钟），前次驱动缺 htcc PATH/LD_LIBRARY_PATH 且 tail 缓冲掩盖进度；补全环境后全过。

覆盖率、支持清单与不支持清单详见 `results/2026-12-20/summary.md`；运行日志见 `logs/2026-12-20/`；复现脚本 `code/run_tests.sh`。
