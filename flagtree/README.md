# flagtree 测试结论

flagtree（FlagOS FlagTree 0.5.0 + mars codegen 后端）测试记录，**倒序排列（最新测试日期在前）**。
测试方法与环境详见 `process/method.md`；原始数据与汇总见 `results/`；运行日志见 `logs/`。

## 测试状态

| 轮次 | 日期 | 状态 |
|---|---|---|
| 真卡算子测试（本 OPS 轮） | — | **待测**（本轮仅盘点，复现脚本已就绪） |
| 历史验证（移植期，AGENTS.md 记录） | 移植期真卡实测 | **kernel 级 8/8 PASS**（vs torch eager 参考 + 厂商 wheel 同机对照，确定性 kernel 位级一致） |

## 结论（2026-12-19 实测）

**结果**：SUMMARY 8/8 PASS（vs torch eager 参考 + 厂商 wheel 位级一致）。

**结论**：mars 后端 kernel 面（vector-add/sum/matmul/softmax/atomic_add）全部通过；hctle/TLE、pyhtshmem/triton_dist 未移植等见已知限制。

覆盖率、支持清单与不支持清单详见 `results/2026-12-19/summary.md`；运行日志见 `logs/2026-12-19/`；复现脚本 `code/run_tests.sh`。

## 盘点（2026-12-19，未产生测试结论）

> 事实来源：`flagtree-mars` 仓库 `AGENTS.md`（main 分支，2026-12-19 拉取）。

### 1. 项目定位

[FlagTree](https://github.com/flagos-ai/FlagTree/) **0.5.0** 基线 + **`mars` codegen
后端**（Triton 3.6.0 血统 + triton-mars 全源码移植线三方合并并入），面向 Mars GPU
（Mars HTHPCC 栈）。产物版本 `flagtree-0.5.0+mars3.10.2.6`；
Mars 版本标识：`flagtree0.5.0-hpcc3.10.2.6`。
**注意**：本项目是 Triton 编译器后端（kernel 编译管线），不是算子库——测试面为
「编译管线产出的 kernel 在真卡的数值正确性」。

- **对应移植仓库**：`flagtree-mars`

### 2. 算子面盘点（接口面/后端面）

- **后端发现与激活**：`FLAGTREE_BACKEND=mars` → `triton.backends: mars` entry point →
  `triton/backends/mars/`（wheel 只打包 mars 后端；nvidia/amd 联编但不入 wheel）。
- **Python 后端模块**：`compiler.py`（HPCCBackend：make_ttir→ttgir→mlir→mlir-opt→llir→
  htcc→hcfatbin）、`driver.py`（HpccDriver，JIT 运行时走 hc_runtime）、`logger.py`
  （可选 launch trace）、`lib/ext_hpcc_mathlib.bc`（hpcc 数学库 bitcode）。
- **import 级自检面**：`triton 3.6.0`、`triton._C.libtriton.mars`、`knobs.mars.use_hpcc`、
  后端发现 `['mars']`、激活驱动 `HpccDriver`、target `GPUTarget(backend='hpcc', arch=80,
  warp_size=64)`。
- **kernel 级验证面**（验证脚本覆盖的算子族）：vector-add（f32/f16/bf16）、sum-reduction、
  matmul（fp16/bf16）、softmax、atomic-add；参考值 = torch eager。

### 3. 测试命令与期望结果

| 项 | 命令 | 期望（历史验证，AGENTS.md） |
|---|---|---|
| kernel 级验证 | `flagtree_verify.py`（仓库外验证脚本；隔离 venv + `TRITON_BACKENDS_IN_TREE=1`） | **SUMMARY 8/8 PASS**（自产）；厂商 wheel 同脚本 8/8 PASS 对照 |
| import 级自检 | `python -c "import triton; ..."`（后端发现/驱动/target 断言） | 全部 OK（见 §2 自检面） |

历史实测数值（自产 vs 厂商 wheel，同机同脚本）：vector_add f32/f16/bf16 均 0.000e+00；
sum_reduction/matmul/softmax **位级一致**（同一编译管线 + 同一工具链）；atomic_add 容差内
一致（原子加序非确定，预期波动）。
复现脚本：`code/run_tests.sh`（需 `VERIFY_SCRIPT` 指向验证脚本）。

### 4. 已知限制 / 不支持项

1. **hctle/TLE 未移植**：厂商 wheel 含 hctle 方言/passes 与 python 层，本树 compiler.py
   为条件导入（缺失时跳过相关 passes，基础编译路径不依赖）；TLE tile 扩展类 kernel
   不在当前支持范围。
2. **插件形态差异**：mars 代码静态链入 `libtriton.so`（厂商为 dlopen 插件
   `marsTritonPlugin.so`）；功能等价（triton-mars 已验证形态）。
3. **pyhtshmem / triton_dist 未集成**（厂商独立 triton wheel 亦未含；dist 路径为守卫态）。
4. **ext_hpcc_mathlib.bc** 复用 triton-mars 线构建产物（与厂商 wheel 内版本非同一构建，
   符号集一致；上游源码不在本树）。
5. **fp4_to_fp_scaled**：semantic/绑定/lowering 已并入，但未经真卡专项验证（基础套件未覆盖）。

### 5. 真卡机环境（2026-12-19 现状）

- **`venv-flagtree`**（隔离测试 venv，`--system-site-packages` + site-packages 桥接，
  不动主 venv）+ **`flagtree-wheels/`**（预编译 wheel 目录，414 MB/125 文件）。
- 硬件：Mars GPU 真机（HPCC SDK 3.10.2.6）；历史验证与厂商 wheel **同机同脚本对照**。
- 运行注意：`TRITON_BACKENDS_IN_TREE=1`（源码树形态）；`LD_LIBRARY_PATH` 含 SDK
  `lib`、`htgpu_llvm/lib`、ompi 库目录；无该环境变量时后端发现走 entry point
  （防御性跳过的回归点，历史已验证可发现）。

### 6. 目录约定

- `code/run_tests.sh`——复现脚本（env 变量口径，无 IP/凭据）；
- `process/method.md`——测试方法简述（算子面、判据、与 torch 模板口径对应）；
- `results/<YYYY-MM-DD>/`、`logs/<YYYY-MM-DD>/`——每轮测试产物（当前为空，仅 `.gitkeep`）。

## 免责声明

本目录内容为 Mars HTHPCC 平台测试记录，按"现状"提供，不作任何明示或默示担保。
问题反馈与联系：labelnet@foxmail.com。
