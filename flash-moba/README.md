# flash-moba 测试结论与盘点

flash-moba（MoBA 块混合注意力 → Mars HTHPCC）测试记录。结论**倒序排列（最新测试
日期在前）**；本轮先完成盘点，真卡测试结论以「待测」占位。测试方法见
`process/method.md`；复现脚本见 `code/run_tests.sh`；原始数据见 `results/`、日志见 `logs/`。

## 盘点（2026-12-19）

**项目定位**：mit-han-lab/flash-moba 2.0.0（FlashMoBA：Mixture of Block Attention，
FlashAttention-2 衍生 cute/cutlass 代码 + fused block top-k + triton mean-pool）的
Mars HTHPCC **深度移植**——上游面向 SM80（32-lane warp、16x8x16 MMA），移植适配
Mars 执行模型（64-lane warp、16x16x16 MMA）：MMA atoms/线程模型/行统计跨 lane 归约/
gather tensor 替代/smem 重切分（64KB 上限）等。
**对应移植仓库**：flash-moba-mars（tag v2.0.0）。

### 算子面盘点（来源：AGENTS.md）

| 算子面 | 说明 |
|---|---|
| MoBA attention（fwd+bwd） | `flash_moba_attn` varlen 路径：mha/gqa、causal、head dim 32–256、块稀疏 top-k 选择、dropout（fwd/bwd 复现相同模式）、deterministic bwd 冒烟 |
| fused block top-k | 精确 topk 值/索引 vs torch 参考（含非 2 幂 topk） |
| triton mean-pool | `triton_mean_pool.py`（vs torch 参考；含全零 seqlen 边界） |
| 非主路径 | softcap/alibi/local/paged-KV 上游存在但非 MoBA 主路径（softcap/alibi 在本发布线 gate off；未纳入硬件测试网格） |

### 测试命令与期望结果（已有验证数据）

| 测试 | 入口 | 期望结果（历史验证数据） |
|---|---|---|
| attention fwd+bwd | `tests/test_moba_attn.py::test_flash_moba_attn_varlen_output`（上游断言门禁：fwd ≤2× fp16-pytorch-ref 误差、dq/dk/dv ≤3×） | 受控网格 **54/54 通过**（dtype×mha/gqa×causal×hdim{32,64,96,128,160}×6 组 seqlen）；余量宽裕（512×512 topk=4：fwd fp16 0.00098–0.00195 vs pt-ref 0.44–0.79） |
| fused topk | `tests/test_fused_topk.py::test_moba_fused_topk` | **128/128 通过**（(batch,heads,seqlen)×fp16/bf16×hdim{64,128}×causal×chunk{16,32}×topk{4,16,32,33}） |
| triton mean-pool | `tests/test_triton_mean_pool.py::test_mean_pool` | **fp16 全通过**（含全零 seqlen）；**bf16 在 hcTriton 编译器内失败**（"Internal Triton translate mlir to llir error"——工具链 bf16 codegen 缺口，kernel 源码与上游逐字节一致，非移植问题） |
| CSR 块因果探针 | 手工 CSR block-causal 探针（128×128 双列块） | vs `attention_moba_sparse_ref` fp16 舍入级一致（0.05 阈上 0 行） |

### 已知限制 / 不支持项（来源：AGENTS.md，4 项）

1. triton mean-pool bf16：hcTriton codegen（MLIR→LLIR）失败，工具链侧问题；
   fp16 正常（MoBA topk 管线默认路径不受影响）→ 该步在本工具链需 fp16。
2. softcap/alibi/local/paged-KV 路径存在但非主路径：未纳入硬件测试网格
   （softcap/alibi 在本发布线于 `flash_moba_api.cpp` gate off）。
3. hdim256 fwd/bwd tiles 在 64KB smem 下仅 1–2 warps，性能未调优。
4. deterministic bwd 与 dQaccum atomic-add 共用代码（经 `deterministic=True` 冒烟
   验证）；multi-split `dq_accum_split_stride` 网格路径未单独演练。

### 真卡机环境

- `~/venv-moba`：隔离 venv（`--system-site-packages` + 离线 triton/einops wheel；
  运行时经 PYTHONPATH 借 hpcc-torch venv 的 site-packages，`HPCC_PATH` 必导出——
  torch 的 hpcc 集成以 `HPCC_PATH` 为键）；
- `~/flash-moba-wheels`：本树 wheel（`flash_moba-2.0.0+mars<SDK>-cp312-...whl`）。

### 测试状态

- **已有历史验证**：54/54 + 128/128 + mean-pool fp16 全过（2× Mars GPU 真机，
  `CUDA_VISIBLE_DEVICES` 逐 run 固定）。
- **待测**：阶段 2 真卡复测——运行 `code/run_tests.sh`，结果按日期落
  `results/<YYYY-MM-DD>/`、日志落 `logs/<YYYY-MM-DD>/`。

## 结论（2026-12-20 实测）

**结果**：`pytest tests/ -v -x` → **710 passed / 1 failed**（11.05s）。

**结论**：此前「挂起」系 `-q|tail` 缓冲假象，改 `-v` 直接输出后正常运行。710 用例通过（attention fwd/bwd + fused topk 主力 + mean-pool）；1 个 fused_topk 用例边际失败（索引 mismatch 0.71% > 0.5% 阈值，建议复核容差或边界）。完整 no-x 复跑遇慢用例（~48% 处）未完成。详见 `results/2026-12-20/summary.md`。

覆盖率、支持清单与不支持清单详见 `results/2026-12-20/summary.md`；运行日志见 `logs/2026-12-20/`；复现脚本 `code/run_tests.sh`。
