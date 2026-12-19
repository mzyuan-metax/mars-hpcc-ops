# tvm 算子真卡测试结果（2026-12-19）

**环境**：Mars GPU 真机（双卡，CUDA_VISIBLE_DEVICES=0），HPCC 3.10.2.6，tvm 0.18.0+mars3.10.2.6（tvm-venv）
**入口**：`python tvm_verify.py`（设备/编译探针）
**日志**：`../logs/2026-12-19/tvm018-2026-12-19.log`

## 结果与覆盖率

| 测试面 | 结果 | 说明 |
|---|---|---|
| 0.18 线设备探针 + 编译（build OK + hpcc vadd bound schedule） | 通过 | 本轮为**探针级验证** |

## 支持清单（本轮实测确认）

- tvm 0.18.0+mars3.10.2.6 导入 + build OK。
- `hpcc vadd`（bound schedule）编译执行 OK——hpcc 后端（TIR/s_tir→codegen→htcc→hc_runtime）链路通。

## 完整测试套件（历史基线，来源 AGENTS.md）

- 树内 5 组 hpcc 测试面 pytest → **126 passed**（历史基线）。
- 本轮探针级通过；完整 126 套件需树内 pytest 入口（见 `../code/run_tests.sh`）。

## 不支持 / 已知限制（来源 AGENTS.md）

1. **fp16 MMA/WMMA tensorize 8 项**（0.27 线已知限制；0.18 线按 AGENTS 口径单列）。
2. USE_HPCC 子模块边界（仅 4 子模块）。
3. ompi / PATH 硬依赖（htcc 须在 PATH）。

## 0.27 线（tvm027-venv + tvm-mars-027-src）

- 本轮未跑完整套件（0.27 线 fp16 MMA tensorize 已知限制）；0.18 探针通过作为后端链路参照。

## 备注

- 复现：`../code/run_tests.sh`（htcc 须在 PATH；USE_HPCC=ON 构建口径见 AGENTS.md）。