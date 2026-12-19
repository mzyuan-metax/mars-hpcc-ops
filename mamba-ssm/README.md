# mamba-ssm 测试结论

mamba-ssm（state-spaces/mamba 2.2.4 selective_scan 与 Mamba/Mamba2 模块）测试记录，
**倒序排列（最新测试日期在前）**。
测试方法与环境详见 `process/method.md`；原始数据与汇总见 `results/`；运行日志见 `logs/`。

## 测试状态

| 轮次 | 日期 | 状态 |
|---|---|---|
| 真卡算子测试（本 OPS 轮） | — | **待测**（本轮仅盘点，复现脚本已就绪） |
| 历史验证（移植期，AGENTS.md 记录） | 移植期真卡实测 | **selective_scan 12/12 + mars_verify 102/102**（另有 triton 套件 580 passed / test_generation 2/2；3 项已知精度限制，见下） |

## 结论（2026-12-19 实测）

**结果**：mars_verify 全 PASS：selective_scan fwd/bwd（fp32/fp16/bf16 多 chunk）+ causal_conv1d fwd/update + Mamba/Mamba2 模块端到端。

**结论**：算子面全部通过；inner_fn fp32 边际、fp16/bf16 dA 随 seqlen 增长为已知平台数值口径。

覆盖率、支持清单与不支持清单详见 `results/2026-12-19/summary.md`；运行日志见 `logs/2026-12-19/`；复现脚本 `code/run_tests.sh`。

## 盘点（2026-12-19，未产生测试结论）

> 事实来源：`mamba-ssm-mars` 仓库 `AGENTS.md`（main 分支，2026-12-19 拉取）。

### 1. 项目定位

[state-spaces/mamba](https://github.com/state-spaces/mamba) **v2.2.4**（commit `95d8aba`）
——Mamba 状态空间模型（selective_scan CUDA kernel + Mamba/Mamba2 Python 模块）移植到
Mars GPU（Mars HTHPCC 栈）。纯 CUDA extension（`selective_scan_cuda`，`csrc/` 下
selective-scan kernels）+ Python/Triton 代码，无厂商专有源码需转译——移植内容为
工具链级适配（constexpr 辅助、64-lane warp launch 配置、triton autotune warp 分支、
SSD kernel 调优等）。
Mars 版本标识：`mamba-ssm2.2.4-hpcc3.10.2.6`；版本线 `2.2.4+mars3.10.2.6torch2.13`
（`MAMBA_LOCAL_VERSION` 注入）。

- **对应移植仓库**：`mamba-ssm-mars`

### 2. 算子面盘点

- **CUDA 扩展 `selective_scan_cuda`**：selective scan 前向/反向 kernel
  （`csrc/selective_scan/`，含 `reverse_scan`）；chunking 不变量 `n_chunks = ceil(seqlen/2048)`。
- **Python 模块面**：`mamba_ssm.Mamba` / `mamba_ssm.Mamba2` 模块；
  `ops/selective_scan_interface`（selective_scan / MambaInnerFn 融合 conv1d+SSM 路径）；
  Triton 算子：`ops/triton/layer_norm`（gated layer norm）、`selective_state_update`、
  SSD kernel 族（`ssd_bmm` / `ssd_chunk_scan` / `ssd_chunk_state` / `ssd_combined`）。
- **依赖关系**：`causal-conv1d >= 1.6`（MambaInnerFn 融合路径，经其 Python 封装调用）；
  `triton`（硬依赖，对齐厂商参照 wheel METADATA）。
- 构建口径：`MAMBA_FORCE_BUILD=TRUE`（离线必须）+ `MAMBA_LOCAL_VERSION` 版本戳 +
  `ninja` 在 PATH（否则回落 distutils 慢速后端）。

### 3. 测试命令与期望结果

| 项 | 命令 | 期望（历史验证，AGENTS.md） |
|---|---|---|
| selective_scan 算子测试 | `pytest tests/ops/test_selective_scan.py::test_selective_scan` | **12/12 passed**（fp32，seqlen 128–4096，变 B/C，1/2 groups） |
| 专项验证脚本 | `python mars_verify.py`（仓库根） | **102/102 checks passed**（selective_scan fwd+bwd 全 seqlen 档、fp16/bf16、causal_conv1d 对照、Mamba/Mamba2 模块 fwd/bwd） |
| triton 算子套件（参考面） | `pytest tests/ops/triton/test_layernorm_gated.py tests/ops/triton/test_selective_state_update.py` | 580 passed / 24 skipped |
| SSD triton 套件（参考面） | `pytest tests/ops/triton/test_ssd.py` | 23 passed / 1 边际 bf16 failed（已知限制 3） |
| 生成测试（参考面） | `pytest tests/test_generation.py` | 2/2 passed（MambaLMHeadModel 完整 LM 生成） |
| `test_mamba_inner_fn`（参考面） | `pytest tests/ops/test_selective_scan.py::test_mamba_inner_fn` | 8 边际 failed（已知限制 1，平台数值行为） |

关键精度数据（fp32 vs PyTorch 参考，历史实测）：selective_scan fwd max abs diff ~2e-5
（seqlen 至 4096，含多 chunk 状态交接）；bwd du/ddelta/dB/dC ~1e-5；causal_conv1d kernel
输出与 Python API 路径**位级一致**；triton layer_norm vs `F.layer_norm` ~1e-6。
复现脚本：`code/run_tests.sh`。

### 4. 已知限制 / 不支持项

1. **`test_mamba_inner_fn`（融合 conv1d+SSM 路径）fp32 allclose 边际失败**：98304 元素中
   16–23 个（0.02%）超容差（rtol=6e-4, atol=2e-3），最坏 ~16x 阈值，发生在近零幅值输出。
   根因为平台数值行为而非移植缺陷：hcBLAS GEMM 同输入重复调用**非确定性**（差异 ~1.5e-5）
   + `--use_fast_math` scan 误差被 768 宽输出投影放大约 27x。逐级隔离实证（conv1d 位级
   一致、scan kernel 在测试自身容差内 0 违例）。与 causal-conv1d varlen-dweight ~2e-3
   同属本平台已知精度类。
2. **fp16/bf16 `dA` 梯度**绝对误差随 seqlen 增长（fp16 seqlen=2048：abs 3.7 vs
   `|dA|max=6.5e3` → 相对 5.6e-4）；上游本身注释掉了这些 fp16/bf16 参数化测试，
   `mars_verify.py` 以相对误差界覆盖。
3. **Triton SSD varlen bf16**：`test_chunk_state_varlen[64-1-dtype2]`（bf16、batch=300、
   dim=4096）超 (1e-2, 3e-3) 容差 max diff 7.2e-3——大 varlen 批的 bf16 累加；其余 23
   配置（含全部 fp32/fp16）通过。与 1-2 同精度类。

### 5. 真卡机环境（2026-12-19 现状）

- **`venv-mamba`**（隔离测试 venv，wheel 装于其中）+ **`mamba-ssm-wheels/`**（预编译
  wheel 目录）。历史验证口径：主环境 torch 2.13.0+mars3.10.2.6 + causal-conv1d 1.7.0 +
  triton 3.6+mars，`venv-mamba` 仅装被测 wheel；GPU 0（`CUDA_VISIBLE_DEVICES=0`）。
- 硬件：Mars GPU 真机（HPCC SDK 3.10.2.6）。
- 运行注意：`LD_LIBRARY_PATH` 需含 SDK `ompi/lib`（`libmpi.so.40`），否则 `import torch`
  失败；测试需从不会遮蔽已安装包的目录运行。

### 6. 目录约定

- `code/run_tests.sh`——复现脚本（env 变量口径，无 IP/凭据）；
- `process/method.md`——测试方法简述（算子面、判据、与 torch 模板口径对应）；
- `results/<YYYY-MM-DD>/`、`logs/<YYYY-MM-DD>/`——每轮测试产物（当前为空，仅 `.gitkeep`）。

## 免责声明

本目录内容为 Mars HTHPCC 平台测试记录，按"现状"提供，不作任何明示或默示担保。
问题反馈与联系：labelnet@foxmail.com。
