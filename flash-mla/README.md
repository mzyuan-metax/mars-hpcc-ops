# flash-mla 测试结论与盘点

flash-mla（FlashMLA → Mars HTHPCC）测试记录。结论**倒序排列（最新测试日期在前）**；
本轮先完成盘点，真卡测试结论以「待测」占位。测试方法见 `process/method.md`；
复现脚本见 `code/run_tests.sh`；原始数据见 `results/`、日志见 `logs/`。

## 盘点（2026-12-19）

**项目定位**：FlashMLA 1.0.1（MLA，Multi-head Latent Attention 高效解码 kernel 库）
的 Mars HTHPCC 源码移植——基于 FlashAttention-2（2.6.3）实现，依赖 HPCC 工具链与
hctlass（csrc/ 自带 vendored，无需外部下载）；命名空间/工具链迁移移植（563 文件），
编译链经 cu-bridge（nvcc→cucc→htcc）。
**对应移植仓库**：flash-mla-mars（孤儿单提交 + tag v1.0.1）。

### 算子面盘点（来源：AGENTS.md）

| 接口 | 说明 |
|---|---|
| `get_mla_metadata` | MLA 解码调度元数据 |
| `flash_mla_with_kvcache` | MLA paged-KV 解码前向：fp16/bf16、Multi-Token Prediction ≥1、paged kvcache（block size = 2^n）、causal/varlen |

仅解码（decode）路径；prefill 通用注意力由 FlashAttention 系承担。

### 测试命令与期望结果（已有验证数据）

| 测试 | 入口 | 期望结果（历史验证数据） |
|---|---|---|
| 真卡功能 | `python tests/test_flash_mla.py` | `flash_mla` vs 参考 SDPA，bf16 + fp16 多 shape（causal/varlen、block 1/16/64）**cos < 1e-5 全部通过** |
| 性能基线 | `benchmark/` | 可选（本轮不作判据） |

### 已知限制 / 不支持项（来源：AGENTS.md §7，3 项）

1. 仅解码（decode）路径的 MLA kernel；prefill 通用注意力请用 FlashAttention 系。
2. 支持 fp16/bf16 激活；无 fp8/int8 权重量化路径（未纳入、未实测）；KV cache 以
   paged block（block size 2^n）组织，属显存布局优化而非量化。
3. `.gitmodules` 的 NVIDIA cutlass 条目为遗留占位，未参与构建（csrc/ 自带 vendored
   hctlass）——勿被误导去拉取该子模块。

### 真卡机环境

- `~/flash-mla-wheels`：本树 wheel（`flash_mla-1.0.1+mars<SDK>torch<torch>-cp312-...whl`）；
- **无专属 venv**——阶段 2 复测需先建新 venv（基于 fa-venv python，`.pth` 桥接
  torch/hcTriton site-packages）并离线安装 wheel；`code/run_tests.sh` 以 `VENV`
  环境变量强制指定（未设置即报错退出）。

### 测试状态

- **已有历史验证**：tests/test_flash_mla.py 真卡通过（cos < 1e-5，bf16+fp16 多 shape）。
- **待测**：阶段 2 真卡复测——先按环境节建 venv 装 wheel，再运行 `code/run_tests.sh`；
  结果按日期落 `results/<YYYY-MM-DD>/`、日志落 `logs/<YYYY-MM-DD>/`。

## 结论（2026-12-19 实测）

**结果**：384 passed / 1 error（305s）；唯一 error 为 pytest fixture 缺陷（未装饰函数），非算子缺口。

**结论**：paged decode 注意力（get_mla_metadata/flash_mla_with_kvcache，fp16/bf16、causal/varlen、MTP≥1）实质全过。

覆盖率、支持清单与不支持清单详见 `results/2026-12-19/summary.md`；运行日志见 `logs/2026-12-19/`；复现脚本 `code/run_tests.sh`。
