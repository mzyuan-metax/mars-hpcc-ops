# tvm-ffi 测试方法

> 测试代码见 `../code/run_tests.sh`，结果与日志见 `../results/`、`../logs/`。

## 1. 测什么（算子面）

- 本包是 **FFI/DLPack 类型层**（hpcc 设备类型），不含计算 kernel——没有算子覆盖口径；
- 测试面 = hpcc 设备类型的**表示与交换语义**：设备构造、枚举映射、与消费方（tilelang）的配对。

## 2. 怎么测

| 层 | 入口 | 说明 |
|---|---|---|
| 设备构造 | `code/run_tests.sh` 内联 | `tvm_ffi.Device('hpcc', 0)` 输出精确匹配 |
| 枚举映射 | 同上 | `tvm_ffi.DLDeviceType.kDLHPCC == 19` |
| 消费方配对 | 经 tilelang/tileops 条目间接覆盖 | 本仓不重复跑 |

## 3. 判据

- 精确字符串匹配：`device(type='hpcc', index=0)`、`<DLDeviceType.kDLHPCC: 19>`；
- 探针进程 rc=0 且输出匹配 → pass；任何偏差 → error（逐条落日志）。

## 4. 分类口径（与 torch 模板对应）

| 本项目状态 | torch 模板五类 | 说明 |
|---|---|---|
| pass | 支持 | 输出精确匹配 |
| error | 错误 | 输出不匹配/运行失败 |
| unsupported | 不支持 | 不适用（类型层无能力缺口口径） |
| skip | 跳过 | 不适用 |
| poison | 崩溃 | 段错误/卡死（隔离单列） |

## 5. 环境

- `~/tvmffi-test-venv` + tvm-ffi-wheels；构建不需要 GPU；HPCC SDK 3.10.2.6；
- 与 tilelang 0.1.13 的 ABI 配对（`apache-tvm-ffi >= 0.1.11, < 0.1.13`）。
