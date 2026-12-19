# tileops 测试方法

> 测试代码见 `../code/run_tests.sh`，结果与日志见 `../results/`、`../logs/`。

## 1. 测什么（算子面）

- spec 驱动算子库的功能面：二元算术（binary_arith）与归约（argreduce）两组用例；
- 运行栈链路本身也是被测面对象：TileOPs → tilelang hpcc 后端 → htcc → Mars GPU，
  任一环节版本错配都会以 JIT/ABI 错误暴露。

## 2. 怎么测

| 层 | 入口 | 说明 |
|---|---|---|
| 算子套件 | `code/run_tests.sh` 驱动 tileops 树 pytest 两组 | 前置 `TILELANG_CACHE_DIR` 隔离 JIT 缓存 |

## 3. 判据

- pytest 汇总与历史一致：**271 passed / 1 xfailed / 1 xpassed**；
- xfailed/xpassed 属白名单机制（`tests/xfail_whitelist.py`）预期行为，不计失败；
- 失败先核对版本配对（tilelang==0.1.13+mars3.10.2.6、apache-tvm-ffi 0.1.11 系），
  再按 error 口径逐条落日志。

## 4. 分类口径（与 torch 模板对应）

| 本项目状态 | torch 模板五类 | 说明 |
|---|---|---|
| pass | 支持 | 用例通过 |
| error | 错误 | 运行失败/数值错误（日志逐条） |
| unsupported | 不支持 | 干净 not-implemented 家族 |
| skip/xfailed | 跳过 | 白名单预期项（单列） |
| 已知限制 | —（单列） | 量化算子未专项等 AGENTS.md 登记项 |
| poison | 崩溃 | 段错误/卡死（隔离单列） |

## 5. 环境

- `~/tileops-venv`（Python 3.12）；离线安装：依赖 `--no-index --find-links <wheel 目录>`，
  本仓 `pip install --no-deps --no-build-isolation -e .`（tilelang 由 mars 生态供包，不在公共索引）；
- `LD_LIBRARY_PATH` 含 `$HPCC_PATH/ompi/lib`；`htcc` 在 PATH；跑前 `ht-smi` 确认 GPU 空闲。
