# hcoplib 测试方法

> 对齐 mars-hpcc-ops 约定（见 `../../README.md`；口径基准：`../../torch/process/op-coverage-method.md`）。
> 本轮为盘点轮，方法在真卡测试执行时生效。

## 1. 测试对象与算子面

- 对象：`hcoplib`（自研推理算子库，版本线 0.4.17）构建产出的扩展（Mars HTHPCC 栈，
  `cmake_hpcc` 编译；abi3 + 标准 ABI）。
- 算子面（6 扩展模块）：`hcoplib.op`（default 共享算子，硬依赖）、`hcoplib._C` +
  `hcoplib._moe_C`（vLLM 栈：注意力/采样/量化 gemm 含 GPTQ Marlin、MoE 路由聚合）、
  `hcoplib.sgl_kernel` + `hcoplib.sgl_grouped_gemm_cuda`（SGLang 栈：grouped gemm
  int8/w4a16）、`hcoplib.lmdeploy`（LMDeploy 栈）。CV 算子为独立 deb（不在主 wheel 口径）。

## 2. 测试命令与判据

| 项 | 命令 | 判过标准（AGENTS.md 历史口径） |
|---|---|---|
| 导入期自检 | 六模块 import + `hcoplib_version` | import ok；六模块真卡加载 OK；版本兼容校验通过 |
| 算子单测 | `pytest unit_test/`（默认 `-m 'not full'`） | **14/14 全 PASS**（含 vllm 栈装毕复跑 test_vllm_gptq_gemm 5 passed） |

判读规则：
- **主口径 = 14/14**；单测直接从编译扩展导入（如 `from hcoplib.op import rms_norm`、
  `torch.ops._C.paged_attention_v1`）——扩展级失败即对应模块问题；
- `_C`/`_moe_C` 导入失败通常 = 构建时对应 `BUILD_*_SUBMODULE` 为 OFF（先查构建开关
  再定性缺口）；
- 导入期版本校验三项检查（构建 vs 运行 SDK 兼容、最低下限 3.8.2、release 主次版本
  一致）失败即 `sys.exit(1)`——**环境前置条件**，不计算子缺口；
- `-m full` 扩展用例为加跑面（默认跳过）；
- `flash_attn` 未安装仅告警，不影响导入与算子使用（非判据）。

## 3. 与 torch 模板口径的对应

| torch 模板状态 | 本项目映射 |
|---|---|
| pass | unit_test 用例 PASS |
| unsupported（预期行为） | CV 算子不在主 wheel（deb 分发）；GPTQ Marlin 关时对应算子不构建（`ENABLE_BUILD_GPTQ_MARLIN_OP` 口径） |
| error（非缺口定性） | 版本校验/依赖缺失类失败（setuptools、regex、torch≥2.10 环境类，AGENTS.md §5 已知坑，先按环境规避再定性） |
| skip | `-m 'not full'` 默认跳过的扩展用例（计数单列） |
| poison | 无已知项；出现即隔离记录 |

## 4. 环境

- Mars GPU 真机，HPCC SDK 3.10.2.6（≥ 最低兼容 3.8.2）；单卡（`CUDA_VISIBLE_DEVICES=0`）。
- Python 环境：**hcoplib-venv**；PyTorch ≥ 2.10 且安装/编译环境一致。
- 构建/测试前置：仓库根 `source env.sh`（或 `env_local.sh`）——`cmake_hpcc`、HPCC 工具链
  与 `HPCC_PATH` 必须上 PATH，venv bin 亦须在 PATH（`cmake_mock` 找 cmake）。
- 单测来源：`hcoplib` 源码仓 `unit_test/`（`REPO_DIR` 指定）；测试须在不会遮蔽已安装包
  的工作目录运行（脚本经 mktemp 规避）。

## 5. 产物落盘

- `results/<日期>/junit.xml` + `hcoplib.jsonl`（逐用例）；
- `logs/<日期>/selfcheck-*.log`、`pytest-unit_test-*.log`、`summary-*.log`；
- 14 项逐条 PASS/FAIL 与版本校验输出入汇总，README 顶部倒序补结论。
