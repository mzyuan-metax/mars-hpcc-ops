# flash-kda 测试结论与盘点

flash-kda（KDA 线性注意力算子 → Mars HTHPCC）测试记录。结论**倒序排列（最新测试
日期在前）**；本轮先完成盘点，真卡测试结论以「待测」占位。
测试方法见 `process/method.md`；复现脚本见 `code/run_tests.sh`；原始数据见 `results/`、日志见 `logs/`。

## 盘点（2026-12-19）

**项目定位**：MoonshotAI FlashKDA 0.0.1（KDA，Kimi Delta Attention）的 Mars HTHPCC
移植——纯 Python + Triton 包（无 CUDA C++/native extension）；上游 SM90 csrc 经
实证为死路，内核采用 vendored fla `fused_recurrent_kda`（token 级递归单 kernel，
fp32 状态），数学语义与上游 chunked 实现等价。
**对应移植仓库**：flash-kda-mars（tag v0.0.1）。

### 算子面盘点（来源：AGENTS.md）

| 接口 | 说明 |
|---|---|
| `flash_kda.fwd` | KDA delta-rule 前向：q/k/v/g/beta/A_log/dt_bias/lower_bound/scale；in-place `out`；varlen（cu_seqlens，B==1）；initial_state/final_state `[N,H,V,K]`（bf16/fp32） |
| `flash_kda.get_workspace_size` | 契约保留；本实现无需 workspace，恒返回 0 |

输入契约：K=V=128、bf16/fp32、contiguous；GVA（H_v≠H）拒绝；仅前向（无 backward）。

### 测试命令与期望结果（已有验证数据）

| 测试 | 入口 | 期望结果（历史验证数据，2026-12-18） |
|---|---|---|
| 真卡功能 | `tests/test_fwd_mars.py` | 5 用例全 PASS（nostate×2 / bf16 init+final state / varlen [130,300] / g~N(0,8) 门控极值）；判据：vs torch_ref err_ratio ≤1e-2（实测 ~4e-3）、vs 厂商 oracle max_abs ≤5e-2 且 err_ratio ≤1e-2（实测 max_abs ≤4.9e-4）；输出全有限、stderr 零 HCR 报错 |
| 附加冒烟 | `lower_bound=None`（pure-triton softplus 回退路径） | 输出有限，通过 |
| 厂商 oracle（可选） | `KDA_VENDOR_SO=<厂商 .so 路径>` 环境变量启用第二参照 | 同上判据 |

### 已知限制 / 不支持项（来源：AGENTS.md，6 项）

1. 算法路径为 token 级递归（O(T) 顺序步），非上游分块并行实现——长序列（T≫1k）
   吞吐低于 chunked；chunked Triton 路径的 hcTriton 阻塞修复后可切换。
2. hcTriton 工具链缺口（上游栈问题）：tile 乘积 feeding trans/dot 触发
   `hpcc.shfl.sync` 未注册；bf16 tile 级 `tl.sum` lowering 缺口——本实现已绕开两者。
3. 厂商原生 oracle 的 fp32 state 路径在该 SDK 上有缺陷（fp32 final_state → trap、
   非零 fp32 initial_state → NaN）；与厂商对比请使用 bf16 state 或无 state。
4. torch.compile 不可用（栈限制；本树未使用，无影响）。
5. 契约固有约束：仅前向；K=V=128；不支持 GVA；varlen 要求 B==1 且 cu_seqlens int64。
6. 上游大 shape 测试（B=1,T=8192,H=96）未纳入验证（token 级递归过慢）；已验证面
   覆盖 H∈{2,4}、T∈{128..512}、varlen、bf16 state、门控极值扫描。

### 真卡机环境

- `~/venv-kda`：基础 venv（早期）；
- `~/venv-kda-ours`：本树 wheel 测试 venv（`--system-site-packages` + `.pth` 桥接
  fa-venv 的 torch/hcTriton）；
- `~/venv-kda-vendor`：厂商 wheel 参照 venv（只读）；
- `~/flash-kda-wheels`：本树 wheel（`flash_kda-0.0.1+mars<SDK>torch<torch>-py3-none-any.whl`）。

### 测试状态

- **已有历史验证**：5/5 用例 PASS + softplus 回退冒烟（2026-12-18，数据见上）。
- **待测**：阶段 2 真卡复测——运行 `code/run_tests.sh`，结果按日期落
  `results/<YYYY-MM-DD>/`、日志落 `logs/<YYYY-MM-DD>/`。

## 结论（2026-12-19 实测）

**结果**：ALL PASS（nostate/state/varlen/gN0 用例 vs torch_ref，err_ratio≤5.1e-3 < 1e-2，finite）。

**结论**：KDA fwd（fla fused_recurrent_kda 路线）全部通过；SM90 CUDA 轨死路、chunk_kda 编译失败为已知工具链缺口。

覆盖率、支持清单与不支持清单详见 `results/2026-12-19/summary.md`；运行日志见 `logs/2026-12-19/`；复现脚本 `code/run_tests.sh`。
