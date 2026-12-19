# triton 算子真卡测试结果（2026-12-19）

**环境**：Mars GPU 真机（双卡，CUDA_VISIBLE_DEVICES=0），HPCC 3.10.2.6，triton 3.9.0（triton39-venv）
**入口**：`python triton39_verify.py`（编译面验证）
**日志**：`../logs/2026-12-19/triton39-surface-2026-12-19.log`

## 结果与覆盖率

| 测试面 | 结果 | 说明 |
|---|---|---|
| mars codegen 后端编译面（模块属性 / 编译选项 / pass 管线 / JIT 表面） | 通过 | 本轮为**编译面验证**（非数值 kernel 对拍） |

## 支持清单（本轮实测确认）

- mars 后端模块属性完整：`link_extern_libs / load_dialects / mlir_opt / passes / translate_llvmir_to_hcfatbin / translate_mlir_to_llir`。
- `mars.passes.ttgpuir` pass 管线齐全（add_pipeline_hpcc、tritonmarsgpu 优化 pass 族、int8 layout、smem 优化等）。
- `parse_options`：HPCCOptions 正确（warp_size=64、supported_fp8_dtypes=('fp8e5','fp8e4b15','fp8e4nv')、dot 精度族、pipeline='basic'、ext_libdevice/kernel_libdevice/libdevice 链接）。
- `hpcc_get_kernel_name` OK；JITFunction 创建 OK；torch active driver 设备查询 OK。

## 数值 kernel 对拍（历史基线，来源 AGENTS.md）

- 3.9 线：vector-add rel diff 0.0、sum 7.63e-07、fp16 matmul 5.309e-07。
- 3.6 套件：16/16 maxdiff=0.0。
- （本轮 triton39_verify.py 为编译面验证；数值 kernel 套件在移植侧 KERNEL_SUITE 清单注入，见 `../code/run_tests.sh`。）

## 不支持 / 已知限制（来源 AGENTS.md）

1. 3.9 线自 pin LLVM 24-git 方案（构建口径）。
2. 部分 JIT helper 需 `__HPCC__` 软件回退（asm 约束 / warp PTX / libdevice 符号）。
3. 64KB smem/块需降 Triton tile / num_stages。

## 备注

- 复现：`../code/run_tests.sh`（KERNEL_SUITE 清单注入数值 kernel 对拍）。