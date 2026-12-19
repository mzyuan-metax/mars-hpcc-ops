# tilelang 测试方法

> 测试代码见 `../code/run_tests.sh`，结果与日志见 `../results/`、`../logs/`。

## 1. 测什么（算子面）

- `tilelang.hpcc` 后端编译面：TileLang DSL kernel → TVM TIR → hpcc 设备代码 → htcc；
- 历史验证算子面：二元算术/归约算子套件（经配对 tileops-mars 仓库的用例承载）；
- 上游 `testing/python/` 为广度面（hpcc 用例白名单机制），本轮以配对套件为功能口径。

## 2. 怎么测

| 层 | 入口 | 说明 |
|---|---|---|
| import 冒烟 | `code/run_tests.sh` 内联 | 须带 MPI 库路径（`libmpi.so.40`） |
| 算子套件 | 配对 tileops 树 pytest（`TILEOPS_SRC`） | binary_arith + argreduce 两组 |

## 3. 判据

- import：rc=0 且出版本号；
- 套件：pytest 汇总与历史一致——**271 passed / 1 xfailed / 1 xpassed**（xfailed/xpassed 属
  白名单机制预期行为，不计失败）；
- 版本错配（tilelang/tvm-ffi 非配对版本）会引发 JIT/ABI 问题——先核对版本再判读失败。

## 4. 分类口径（与 torch 模板对应）

| 本项目状态 | torch 模板五类 | 说明 |
|---|---|---|
| pass | 支持 | 用例通过 |
| error | 错误 | 运行失败/数值错误（日志逐条） |
| unsupported | 不支持 | 干净 not-implemented 家族 |
| skip/xfailed | 跳过 | 白名单机制预期项（单列） |
| 已知限制 | —（单列） | 量化 kernel 未专项等 AGENTS.md 登记项 |
| poison | 崩溃 | 段错误/卡死（隔离单列） |

## 5. 环境

- `~/tl-build-venv` + tilelang-wheels/tilelang-wheels-extra；`LD_LIBRARY_PATH` 含 `$HPCC_PATH/ompi/lib`；
- 构建树口径：无 `.git` 的源码导出（rsync/解包）得干净版本（`VERSION` 原文）；
  `USE_HPCC=1` 构建只需 `3rdparty/tvm` 子模块（含嵌套 tvm-ffi）。
