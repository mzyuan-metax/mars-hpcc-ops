# tileops 算子真卡测试结果（2026-12-19）—— 测试执行挂起（待排查）

**环境**：Mars GPU 真机（双卡，CUDA_VISIBLE_DEVICES=0），HPCC 3.10.2.6，torch 2.13.0+mars3.10.2.6（tileops-venv，配对 tilelang==0.1.13+mars）
**入口**：`pytest tests/`（tileops-src）
**日志**：`../logs/2026-12-19/`（探测运行未产出——挂起）

## 本轮结果：测试执行挂起（非算子缺口定性）

`pytest tests/` 启动后**挂起**（与 flash-moba 同模式：CPU 0%、GPU 空闲、无输出），collection-only 探测亦未产出 → 手动终止。

**定性**：测试执行挂起（运行栈 TileOPs→tilelang hpcc 后端→htcc→Mars GPU；疑似 tilelang 后端初始化、htcc 调用等待、或 conftest 挂起），**非算子能力缺口定性**。

## 历史基线（来源 AGENTS.md）

- `pytest tests/ops/test_binary_arith.py tests/ops/test_argreduce.py -q` → **271 passed / 1 xfailed / 1 xpassed**。
- spec 驱动 LLM 算子库（binary_arith + argreduce）；roofline 为性能面。
- 离线 editable 安装口径（--no-deps --no-build-isolation）。

## 待排查项（复现路径）

1. 确认 tilelang hpcc 后端在 tileops-venv 内可用（`import tilelang` + 最小编译）。
2. htcc 是否在 PATH（/opt/hpcc/htgpu_llvm/bin）——编译链硬依赖。
3. 逐测试文件运行定位挂起（`pytest tests/ops/test_binary_arith.py -v` 单独跑 + 超时）。
4. conftest.py 初始化（fresh_interpreter / compile_contract 是否 spawn 子进程等待）。

## 备注

- 复现：`../code/run_tests.sh`（版本配对强依赖：tilelang==0.1.13+mars）。