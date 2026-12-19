# triton 测试方法

> 测试代码见 `../code/run_tests.sh`，结果与日志见 `../results/`、`../logs/`。

## 1. 测什么（算子面）

- triton-mars 是**编译器后端**（mars codegen：ttir→ttgir→MLIR→htcc），没有 torch 式
  「算子注册表覆盖」口径；算子面 = 可在 mars 后端编译执行的 kernel 面：
  elementwise（fp16/bf16/fp32）、row 归约、`tl.dot` matmul（MMA / opt-MMA perm）、
  softmax、atomic add、num_warps 1/2/4/8 变体。
- fp8 等量化 dtype dot 路径未专项验证（单列「未覆盖」，不计不支持）。

## 2. 怎么测

| 层 | 入口 | 说明 |
|---|---|---|
| import/版本探针 | `code/run_tests.sh` 内联 | 进程 rc=0 且打印版本号 |
| kernel rel diff | 移植侧 kernel 验证脚本（`KERNEL_SUITE` 清单文件，每行一个脚本，逐脚本一个用例） | 数值 diff 对历史基线 |

## 3. 判据

- 精确匹配类（vector-add）：`max|diff| = 0.0`；
- 数值类（归约/matmul）：rel diff 与历史基线同量级——sum `7.63e-07`、fp16 matmul
  `5.309e-07`、fp32 ieee `1.06e-06`、tf32 `7.1e-04`（tf32 档天然大于 ieee 档，属预期）、
  opt-MMA perm `2.1e-07`；
- 脚本门禁只拦「编译失败/运行崩溃/diff 超基线一个量级以上」的明显回归，
  精确判读以 JSONL 数值记录为准。

## 4. 分类口径（与 torch 模板对应）

| 本项目状态 | torch 模板五类 | 说明 |
|---|---|---|
| pass | 支持 | 执行成功且达基线 |
| error | 错误 | 编译/运行失败或数值超基线（日志逐条） |
| unsupported | 不支持 | 干净 not-implemented 家族（能力缺口） |
| skip | 跳过 | 本栈不适用（单列） |
| 未覆盖 | —（单列） | 量化 dtype dot 路径等未专项项 |
| poison | 崩溃 | 段错误/卡死/上下文污染（隔离单列） |

## 5. 环境

- Mars GPU 双卡真机，HPCC SDK 3.10.2.6；`~/triton39-venv` + b010_wheel（3.9 线自 pin
  LLVM 开发包）；
- `htcc`/`mlir-translate`/`mlir-opt` 经 `HPCC_PATH` 定位，子进程文本交接；
- 离线长构建注意：`nohup setsid ... &` detach + 日志轮询（128 核机全量约数十分钟级）。
