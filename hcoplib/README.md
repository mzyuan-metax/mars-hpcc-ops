# hcoplib 测试结论

hcoplib（Mars HTHPCC 平台自研推理算子库）测试记录，**倒序排列（最新测试日期在前）**。
测试方法与环境详见 `process/method.md`；原始数据与汇总见 `results/`；运行日志见 `logs/`。

## 测试状态

| 轮次 | 日期 | 状态 |
|---|---|---|
| 真卡算子测试（本 OPS 轮） | — | **待测**（本轮仅盘点，复现脚本已就绪） |
| 历史验证（移植期，AGENTS.md 记录） | 真卡实测 | **单测 14/14 全 PASS**（含 vllm 栈装毕后复跑 test_vllm_gptq_gemm 5 passed；六扩展模块真卡加载 OK） |

## 结论（2026-12-20 实测）

**结果**：排除 30 个脚本式测试文件后全量运行，**1830 passed / 13 failed / 584 skipped / 697 errors**（86.61s）。

**结论**：核心算子面 1830 用例通过（6 扩展模块）；697 errors 中 510 源于 fa-venv 缺 `regex` 依赖（环境产物，非算子失败），13 failed 为 beam_numerics rejects 类 + moe_sum_reduce（需复核）。含 regex 的 hcoplib-venv 全量复跑因 moe_router 变体 Triton JIT 过慢（1h25m 至 72%）中断。详见 `results/2026-12-20/summary.md`。

覆盖率、支持清单与不支持清单详见 `results/2026-12-20/summary.md`；运行日志见 `logs/2026-12-20/`；复现脚本 `code/run_tests.sh`。

## 盘点（2026-12-19，未产生测试结论）

> 事实来源：`hcoplib` 仓库 `AGENTS.md`（main 分支，2026-12-19 拉取）。

### 1. 项目定位

hcOpLib——面向 Mars HTHPCC（hpcc）平台**自研**的推理算子库（非开源上游移植）：为
vLLM、SGLang、LMDeploy 等推理框架提供优化算子内核与一组共享「default」算子；内核经
HPCC SDK（`cmake_hpcc`）编译、面向 Mars GPU，通过 6 个 `pybind11`/`TORCH_LIBRARY`
扩展模块暴露给 Python（abi3 + 标准 ABI）。
Mars 版本标识：`hcoplib0.4.17-hpcc3.10.2.6`；版本线 `0.4.17`（main，对应 vLLM 0.33.0 /
SGLang 0.5.22）；自 0.4.9 起要求 PyTorch ≥ 2.10。

- **对应移植仓库**：`hcoplib`（仓库名无 `-mars` 后缀——自研库）

### 2. 算子面盘点（6 扩展模块算子族）

| 扩展模块 | 构建开关 | 算子族 |
|---|---|---|
| `hcoplib.op` | `BUILD_DEFAULT_OP_SUBMODULE`（**必须 ON**，其余模块硬依赖） | default 共享算子：rms_norm 等基础算子 + Triton 回退内核 + `custom_ops` 高层封装 |
| `hcoplib._C` | `BUILD_VLLM_SUBMODULE` | vLLM 栈算子：paged_attention_v1 等注意力/采样 kernel、量化 gemm（含 **GPTQ Marlin**，`ENABLE_BUILD_GPTQ_MARLIN_OP` 门控）、hadamard_transform 等 |
| `hcoplib._moe_C` | `BUILD_VLLM_SUBMODULE` | vLLM MoE 算子：fused_globalize_align_block_size 等 MoE 路由/聚合 kernel |
| `hcoplib.sgl_kernel` | `BUILD_SGLANG_SUBMODULE` | SGLang 栈算子（纯 Python API 层，编译算子来自 hcoplib._C 的同款内核面） |
| `hcoplib.sgl_grouped_gemm_cuda` | `BUILD_SGLANG_SUBMODULE` | SGLang grouped gemm 族：grouped gemm int8、`sgl_moe_fused_w4a16`、`sgl_grouped_gemm_hctlass_int8` |
| `hcoplib.lmdeploy` | `BUILD_LMDEPLOY_SUBMODULE` | LMDeploy 栈算子 |

另有：**CV 算子**独立构建为 deb（不属主 wheel，安装到 `/opt/hpcc-ai/hcoplib`）；
`unit_test/` 70+ pytest 文件（需 Mars 硬件）；`benchmark/`、`htbench/` 性能基准。
构建口径：`source env.sh`（CI/在线，GPTQ Marlin 开）或 `env_local.sh`（本地容器，Marlin 关）
→ `pip install -e . --no-build-isolation` / `python -m build --no-isolation`；
`CUCC_TARGETS` 可收敛默认多目标架构的全量编译。

### 3. 测试命令与期望结果

| 项 | 命令 | 期望（历史验证，AGENTS.md） |
|---|---|---|
| 导入期版本校验 + 六模块加载 | `python -c "import hcoplib, hcoplib.op, hcoplib._C, hcoplib._moe_C, hcoplib.sgl_kernel, hcoplib.sgl_grouped_gemm_cuda, hcoplib.lmdeploy; print('import ok')"` + `hcoplib_version` | import ok；六模块 Mars GPU 真卡加载 OK |
| 算子单测 | `pytest unit_test/`（pyproject 默认 `-m 'not full'` 跳过扩展用例；`-m full` 开启） | **14/14 全 PASS**（含 vllm 栈装毕后复跑 `test_vllm_gptq_gemm` 5 passed） |
| 单文件示例 | `pytest unit_test/test_rms_norm.py` | PASS |

复现脚本：`code/run_tests.sh`。

### 4. 已知限制 / 不支持项

1. **CV（计算机视觉）算子独立于主 wheel**，以 deb 包分发（安装到 `/opt/hpcc-ai/hcoplib`）。
2. **最低兼容 HPCC SDK 3.8.2**（`setup.py` 的 `MIN_COMPATIBILITY_HPCC_VERSION`）；
   **PyTorch ≥ 2.10** 且安装/编译环境需一致（否则 `c10_cuda_check_implementation`
   undefined symbol）。
3. **四架构全量编译耗时与内存显著高于单架构**（资源受限用 `CUCC_TARGETS` 收敛）。
4. **多数内核需真实 Mars GPU 硬件运行**（编译本身可在无卡环境完成）。

（构建侧已知坑 12 条见 AGENTS.md §5：env.sh 未 source、setuptools ≥ 80 冲突、
`STD_CUDA_CHECK` 需 `-DUSE_CUDA` 门控 shim 等——属构建规避，不计算子面限制。）

### 5. 真卡机环境（2026-12-19 现状）

- **`hcoplib-venv`**（专用 Python 环境）。
- 硬件：Mars GPU 真机（HPCC SDK 3.10.2.6，≥ 最低兼容 3.8.2）；历史验证口径为单卡。
- 运行注意：构建/测试前须在仓库根 `source env.sh`（或 `env_local.sh`）——
  `cmake_hpcc`/工具链/`HPCC_PATH` 必须上 PATH；导入期做构建 vs 运行版本兼容校验
  （release 主次版本必须一致），不匹配即 `sys.exit(1)`；`flash_attn` 缺失仅告警。

### 6. 目录约定

- `code/run_tests.sh`——复现脚本（env 变量口径，无 IP/凭据）；
- `process/method.md`——测试方法简述（算子面、判据、与 torch 模板口径对应）；
- `results/<YYYY-MM-DD>/`、`logs/<YYYY-MM-DD>/`——每轮测试产物（当前为空，仅 `.gitkeep`）。

## 免责声明

本目录内容为 Mars HTHPCC 平台测试记录，按"现状"提供，不作任何明示或默示担保。
问题反馈与联系：labelnet@foxmail.com。
