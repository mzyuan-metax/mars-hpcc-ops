# flagtree 测试方法

> 对齐 mars-hpcc-ops 约定（见 `../../README.md`；口径基准：`../../torch/process/op-coverage-method.md`）。
> 本轮为盘点轮，方法在真卡测试执行时生效。

## 1. 测试对象与算子面

- 对象：`flagtree-mars`（FlagTree 0.5.0 + mars codegen 后端）产出的 wheel
  `flagtree-0.5.0+mars3.10.2.6`（Mars HTHPCC 栈）。
- **性质**：Triton 编译器后端，非算子库——测试面是「编译管线（ttir→ttgir→mlir→htcc→
  hcfatbin）产出的 kernel 在真卡的数值正确性」+ 后端发现/驱动激活的接口面。
- kernel 级验证算子族：vector-add（f32/f16/bf16）、sum-reduction、matmul（fp16/bf16）、
  softmax、atomic-add；参考值 = torch eager。

## 2. 测试命令与判据

| 项 | 命令 | 判过标准（AGENTS.md 历史口径） |
|---|---|---|
| import 级自检 | 后端发现 `['mars']`、`triton._C.libtriton.mars`、`knobs.mars.use_hpcc=True`、`HpccDriver`、target `GPUTarget(backend='hpcc', ...)` | 全部 OK |
| kernel 级验证 | `flagtree_verify.py` | **SUMMARY 8/8 PASS**；确定性 kernel 与 torch eager 及厂商 wheel 对照**位级一致** |

判读规则：
- **主口径 = 8/8 PASS**；确定性 kernel（vector-add/sum/matmul/softmax）要求与历史值
  位级一致（同一编译管线 + 同一工具链）；
- atomic_add 允许轮次间波动（原子浮点加序非确定，历史 7.6e-05~9.5e-05 容差内）；
- 厂商 wheel 对照为可选加分面（历史同机同脚本 8/8）；
- 无 `TRITON_BACKENDS_IN_TREE` 时后端发现须走 entry point（回归点，历史已验证）。

## 3. 与 torch 模板口径的对应

| torch 模板状态 | 本项目映射 |
|---|---|
| pass | kernel 用例与 torch eager 参考一致（位级或容差内） |
| unsupported（预期行为） | hctle/TLE 类 kernel（未移植，条件导入守卫）、pyhtshmem/triton_dist（守卫态） |
| error（非缺口定性） | fp4_to_fp_scaled 未专项验证（基础套件未覆盖，出现失败单列复核） |
| skip | 无预期项 |
| poison | 无已知项；kernel 卡死/段错误 → 隔离记录对应编译管线阶段 |

## 4. 环境

- Mars GPU 真机，HPCC SDK 3.10.2.6；单卡（`CUDA_VISIBLE_DEVICES=0`）。
- Python 环境：**venv-flagtree**（`--system-site-packages` + site-packages 桥接，
  不动主 venv）；`TRITON_BACKENDS_IN_TREE=1`（源码树形态）。
- `LD_LIBRARY_PATH` 含 SDK `lib`、`htgpu_llvm/lib`、ompi 库目录。
- 验证脚本 `flagtree_verify.py` 在仓库外（`VERIFY_SCRIPT` 指定）。

## 5. 产物落盘

- `results/<日期>/flagtree.jsonl`（两 suite 各一行）；
- `logs/<日期>/selfcheck-*.log`、`verify-*.log`、`summary-*.log`；
- kernel 用例逐条（PASS/FAIL + 误差值）从 verify 日志提取入汇总，README 顶部倒序补结论。
