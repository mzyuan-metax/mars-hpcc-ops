# tvm-ffi 算子真卡测试结果（2026-12-19）

**环境**：Mars GPU 真机（双卡，CUDA_VISIBLE_DEVICES=0），HPCC 3.10.2.6，tvm_ffi 0.1.11+mars3.10.2.6（tvmffi-test-venv）
**入口**：`python -c "import tvm_ffi; …"`（导入 + 类型层探针）
**日志**：`../logs/2026-12-19/tvm-ffi-2026-12-19.log`

## 结果与覆盖率

| 测试面 | 结果 | 说明 |
|---|---|---|
| tvm_ffi 导入 + 版本 | 通过（0.1.11+mars3.10.2.6） | FFI/DLPack 类型层，无 kernel、无量化 |

## 支持清单（本轮实测确认）

- `tvm_ffi` 0.1.11+mars3.10.2.6 导入成功（版本号确认）。
- FFI/DLPack 类型层注入式扩展（kDLHPCC=19 / kDLHPCCHost=20）——包加载正常。

## 完整探针（历史基线，来源 AGENTS.md）

- Device('hpcc',0) / kDLHPCC 枚举探针精确匹配（3 项 ✅，历史基线）。
- 本轮 venv 无 pytest，完整探针需仓内 harness（`tvm_ffi.device` 为函数式 API，探针脚本见仓内 tests/）。

## 不支持 / 已知限制（来源 AGENTS.md）

1. 无 kernel、无量化（纯类型/FFI 层）。
2. 探针 API 为函数式（`tvm_ffi.device(...)`），非 `device.Device` 类式——调用契约见 AGENTS.md。

## 备注

- 复现：`../code/run_tests.sh`（仓内探针 harness）。