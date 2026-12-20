# block-sparse-attn 测试结论与盘点

block-sparse-attn（块稀疏注意力 → Mars HTHPCC）测试记录。结论**倒序排列（最新
测试日期在前）**；本轮先完成盘点，真卡测试结论以「待测」占位。测试方法见
`process/method.md`；复现脚本见 `code/run_tests.sh`；原始数据见 `results/`、日志见 `logs/`。

## 盘点（2026-12-19）

**项目定位**：mit-han-lab/Block-Sparse-Attention 0.0.2（FlashAttention-2.4.2 衍生
块稀疏注意力 kernel）的 Mars HTHPCC **深度移植**——上游面向 SM80（32-lane、
16x8x16 MMA），移植适配 Mars 执行模型（64-lane、16x16x16 MMA）：MMA atoms/线程模型/
行归约/S_dmask 输出/dropout/反向 dQ 累加/smem 重切分（64KB 上限）等 13 项执行模型适配。
**对应移植仓库**：block-sparse-attn-mars（孤儿单提交 → main + 0.0.2
分支 + tag，Release v0.0.2 + wheel 附件）。

### 算子面盘点（来源：AGENTS.md）

| 算子面 | 说明 |
|---|---|
| 块稀疏注意力 fwd/fwdbwd | `block_sparse_attn_func` 系：blockmask 稀疏（0/0.3/1.0 稀疏度）、causal/local/streaming/exact-streaming/sink 掩码、dropout（fwd/bwd 复现相同模式）、mha/gqa、fp16/bf16、head dim 32/64/128、varlen padding |
| Python 契约 | `_get_block_size()` 返回 Mars GPU tile 尺寸；`convert_flash_attn_S_to_softmax()` 跳过 NVIDIA m16n8k16 片段散射解码（S_dmask 已自然序） |

### 测试命令与期望结果（已有验证数据）

| 测试 | 入口 | 期望结果（历史验证数据） |
|---|---|---|
| 前向套件 | `block_sparse_tests/fwd/full_test.py`（2 dtype × 2 mha/gqa × 3 head dim × 2 seqlen × 3 causal × 2 dropout × 3 稀疏度） | **432 passed** |
| 前向+反向套件 | `block_sparse_tests/fwdbwd/full_test.py`（同网格） | **288 passed** |
| 判据（上游门禁） | `maxdiff(kernel, fp32-ref) ≤ 2× maxdiff(fp16-pytorch-ref, fp32-ref)`（前向；dq/dk/dv 3×） | 实测余量宽裕（例 1024×1024 D=128 causal+dropout：fwd 0.00098 vs pt-ref 0.00195）；dropout 比例与请求一致（p=0.17 → 0.172） |

### 已知限制 / 不支持项（来源：AGENTS.md 执行模型适配节，4 项）

1. 64KB smem/block 硬上限 → tile 按 head dim 重切分（hdim32 (128,64)、hdim64
   (64,64)、hdim128 (32,64)）；**hdim32 反向必须 kBlockM=128**（=64 会使 gmem-copy
   atom 退化单 M-pass、反向梯度出错）。
2. SDK LDSM 仿真只服务 64-lane warp 的 lane<32 → ldmatrix 替换为 DefaultCopy；
   cp.async 为同步仿真（fence/wait 退化 no-op）。
3. 深度绑定 SDK cute atom 与 hctlass 能力——换 SDK 必须复核 atom 在位/LDSM 仿真/
   cp.async 语义/64KB smem 限制（冒烟门禁 = fwd 套件 432 用例）。
4. PTX 可移植化改写（cvt.rn.relu.f16x2.f32、mul.wide.u32、set.le.u32.f16x2 →
   位精确可移植 C++）——性能非原指令路径。

### 真卡机环境

- `~/block-sparse-attn-wheels`：本树 wheel（`block_sparse_attn-0.0.2+mars<SDK>-cp312-...whl`，54MB）；
- **无专属 venv**——阶段 2 复测需先建新 venv（基于 fa-venv python）并离线安装
  wheel；跑测试必须导出 `HPCC_PATH`（torch 的 hpcc 集成以此为键：
  `torch._utils_internal.USE_HPCC`）；`code/run_tests.sh` 以 `VENV` 强制指定。

### 测试状态

- **已有历史验证**：fwd 432 passed + fwdbwd 288 passed（2× Mars GPU 真机）。
- **待测**：阶段 2 真卡复测——先按环境节建 venv 装 wheel，再运行 `code/run_tests.sh`；
  结果按日期落 `results/<YYYY-MM-DD>/`、日志落 `logs/<YYYY-MM-DD>/`。

## 结论（2026-12-20）—— 待测（测试 harness 受阻，根因已定位）

| 日期 | 测试对象 | 结果 | 结论 |
|---|---|---|---|
| 2026-12-20 | block-sparse-attn-mars | 待测（harness 受阻） | pytest 收集/用例阶段大面积 ERROR：测试包 `__init__.py` 相对导入 `from . import utils` 报 `no known parent package`；直接运行无 `__main__` 零输出。属测试打包问题，非算子缺口。历史基线 432+288 passed。详见 `results/2026-12-20/summary.md` |