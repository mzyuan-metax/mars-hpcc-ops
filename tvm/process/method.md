# tvm 测试方法

> 测试代码见 `../code/run_tests.sh`，结果与日志见 `../results/`、`../logs/`。

## 1. 测什么（算子面）

- hpcc 目标后端编译/执行面：TIR/s_tir kernel 经 hpcc codegen → htcc → hc_runtime；
- 树内 hpcc 测试面五组：arch 探测 / launch / codegen / tile 数值（含 MMA）/ WMMA 数值；
- 无 torch 式算子注册表口径——覆盖以树内 hpcc 用例集为准。

## 2. 怎么测

| 层 | 入口 | 说明 |
|---|---|---|
| 设备探针 | `code/run_tests.sh` 内联 | `tvm.device('hpcc',0)` 存在性/属性 |
| backend suite | 移植仓库 pytest 五组 | `code/run_tests.sh` 原样执行 AGENTS.md 验证口径 |

## 3. 判据

- 探针：版本串 `0.27.0+mars3.10.2.6` + `exist=True` + `max_threads_per_block=1024`；
- suite：pytest 全 passed（历史 126）；fp16 tensorize 8 项为已知限制（命中即归「已知限制」，
  不算新缺陷）；
- 失败项逐条落日志供人工复核（error 口径）。

## 4. 分类口径（与 torch 模板对应）

| 本项目状态 | torch 模板五类 | 说明 |
|---|---|---|
| pass | 支持 | pytest 通过 |
| error | 错误 | 运行失败/数值错误（日志逐条） |
| unsupported | 不支持 | 干净 not-implemented 家族（能力缺口） |
| skip | 跳过 | 本栈不适用（单列） |
| 已知限制 | —（单列） | fp16 tensorize 8 项等 AGENTS.md 登记项 |
| poison | 崩溃 | 段错误/卡死（隔离单列） |

## 5. 环境

- `~/tvm-venv` + tvm-wheels-mars/tvm-deps-wheels 物料；Python ≥ 3.10（实测 3.12）；
- `HPCC_PATH`（默认 `/opt/hpcc`）：`htcc` 须在 PATH、`LD_LIBRARY_PATH` 须含 `$HPCC_PATH/ompi/lib`；
- 重建 wheel（无 git 元数据源码树）：`SETUPTOOLS_SCM_PRETEND_VERSION=0.27.0+mars3.10.2.6`，
  且必须 `USE_HPCC=ON`（否则设备 API 未注册）。
