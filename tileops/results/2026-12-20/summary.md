# tileops 算子真卡测试结果（2026-12-20）

**环境**：Mars GPU 真机（单卡，CUDA_VISIBLE_DEVICES=0），HPCC 3.10.2.6，torch 2.13.0+mars（tileops-venv，含 tilelang 0.1.13+mars + apache-tvm-ffi）
**入口**：`pytest tests/ops/test_binary_arith.py tests/ops/test_argreduce.py -v`（tileops-src）
**日志**：`../logs/2026-12-20/tileops-2026-12-20.log`

## 结果与覆盖率

| 测试面 | 结果 | 覆盖率 |
|---|---|---|
| spec 驱动算子库（binary_arith + argreduce，经 tilelang hpcc 后端 → htcc → Mars GPU） | **271 passed / 1 xfailed / 1 xpassed**（462.99s ≈ 7:42） | 100%（计 xfail/xpass 外） |

> 与历史基线（271/1/1）完全一致。运行栈 TileOPs→tilelang hpcc 后端→htcc→Mars GPU 全链路打通。

## 支持清单（本轮实测通过）

- `binary_arith`（binary arithmetic 算子族）：全用例通过。
- `argreduce`（arg/归约算子族）：全用例通过。
- tilelang hpcc 后端编译链：271 个 kernel 经 htcc（`--offload-arch` Mars 架构）编译 + 真卡执行全部通过。

## 不支持 / 已知限制（来源 AGENTS.md）

1. 量化（int8/fp8）路径未专项验证。
2. 版本配对强依赖：tilelang==0.1.13+mars（tileops-venv 已固化）。
3. autotune 缓存白名单（构建口径）。
4. roofline 为性能面（非本轮算子正确性口径）。

## 备注（修正此前误判）

- 此前一轮记为「测试执行挂起」系**误判**：实为 tilelang→htcc 对 271 个 kernel 的 JIT 编译耗时（约 7:42），非挂起。前次驱动未设 `LD_LIBRARY_PATH`/htcc PATH 且 `| tail` 缓冲掩盖进度，造成假象；本轮补全环境 + 耐心等待后全过。
- 复现：`../code/run_tests.sh`（须 export htcc PATH + LD_LIBRARY_PATH；JIT 编译约 8 分钟，勿误判挂起）。