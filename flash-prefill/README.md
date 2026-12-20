# flash-prefill 测试结论与盘点

flash-prefill（块稀疏 prefill 注意力 → Mars HTHPCC）测试记录。结论**倒序排列
（最新测试日期在前）**；本轮先完成盘点，真卡测试结论以「待测」占位。测试方法见
`process/method.md`；复现脚本见 `code/run_tests.sh`；原始数据见 `results/`、日志见 `logs/`。

## 盘点（2026-12-19）

**项目定位**：qhfan/FlashPrefill（论文官方实现，"Instantaneous Pattern Discovery
and Thresholding for Ultra-Fast Long-Context Prefilling"）的 Mars HTHPCC 移植树
——纯 Python + Triton 包（4 类 Triton kernel：块均值/块打分/阈值选块/块稀疏 flash
前向），无 csrc/native extension，免 cu-bridge 编译链（`py3-none-any` wheel）。
**对应移植仓库**：flash-prefill-mars（孤儿单提交 + tag v1.0.0 + release）。

### 算子面盘点（来源：AGENTS.md）

| 算子面 | 说明 |
|---|---|
| 块稀疏 prefill 前向（native） | BSHD 定长：MHA/GQA（Hq=8/Hk=2 形态）、fp16/bf16、阈值参数（alpha/window/attention_sink/last_n_blocks_full） |
| 块稀疏前向（varlen） | cu_seqlens 打包变长（2 条序列 384/256 形态）、fp16/bf16 |
| 内部 kernel 面 | compute_mean_vector(_varlen)（块均值，fp32 累加）、块打分、阈值选块、块稀疏 flash 前向 |

算子约束（上游固有）：自注意力 prefill（key_len==query_len）；varlen 路径
block_size==k_stride；native 路径 block_size 建议 2 的幂且 ≥ Q/K tile。

### 测试命令与期望结果（已有验证数据）

| 测试 | 入口 | 期望结果（历史验证数据，2026-12-18） |
|---|---|---|
| 功能测试 | `tests/test_flash_prefill_mars.py`（上游无测试，本树新增） | 7 用例全 PASS：native fp16 9.77e-4 / bf16 7.81e-3、GQA fp16 1.95e-3、varlen(384/256) fp16+bf16；判过：输出全有限，max\|diff\| fp16 ≤2e-2、bf16 ≤5e-2 |
| 稀疏路径 sanity | 默认阈值参数（attention_sink=2, window=4, alpha=0.7, last_n_blocks_full=2，S=1024） | fp16/bf16 输出全有限、量级正常（max\|o\|≈3.3/2.9）；autotune 全配置跑通无 HCR 报错 |

测试原理：稀疏阈值放宽到全选（alpha=0、window 全覆盖、sink=0、last_n_blocks_full≥
tile 数）→ 块稀疏 kernel 必须还原 dense attention（dense causal fp32 数学参考）。

### 已知限制 / 不支持项（来源：AGENTS.md，6 项）

1. 仅前向：上游即 `@torch.no_grad()` 纯前向算子，无 backward。
2. torch.compile 不可用（栈限制）：`deal_output_score`/`normalize_scores` 回退
   eager，语义一致，仅损失主机端融合加速。
3. bf16 tile 级 `tl.sum` 缺口（hcTriton）：已在算子内绕开（fp32 累加）；其他代码
   同模式会踩坑。
4. 大 tile 高 stage autotune 配置被裁（Q_TILE=K_TILE=128 且 num_stages≥4 的 8
   配置——private memory 超 4KB/thread 上限；后端修复后可恢复）。
5. 评测/集成脚本未验证：`ruler/`、`mllm/`、`patches/`（vLLM/Qwen-VL patch）依赖
   transformers/vllm/flash_attn 与真实权重，超出算子级验证范围。
6. HCR 运行期 `private memory` 告警 → 先疑 autotune 大 tile 高 stage 配置
   （单配置 sweep 排查）。

### 真卡机环境

- `~/venv-prefill`：隔离 venv（基于 fa-venv python；`--system-site-packages` 只暴露
  基座 site-packages，**必须 PYTHONPATH 显式带 fa-venv site-packages** 借
  torch/hcTriton）；
- `~/flash-prefill-wheels`：本树 wheel（`flash_prefill-1.0.0+mars<SDK>-py3-none-any.whl`，11.9KB）。

### 测试状态

- **已有历史验证**：7/7 功能用例 + 稀疏 sanity（2026-12-18，数据见上）。
- **待测**：阶段 2 真卡复测——运行 `code/run_tests.sh`，结果按日期落
  `results/<YYYY-MM-DD>/`、日志落 `logs/<YYYY-MM-DD>/`。

## 结论（2026-12-20 实测）

**结果**：脚本模式 **5/5 ALL PASS**（native_forward fp16/GQA + varlen fp16/bf16，vs dense 参考，max|diff| 均在 atol 内）。

**结论**：此前 pytest「2 ERROR」系测试为脚本式（裸 `dtype` 参数被误解析为 fixture），非算子缺口；按 `__main__` 脚本模式运行 5/5 全过。详见 `results/2026-12-20/summary.md`。

覆盖率、支持清单与不支持清单详见 `results/2026-12-20/summary.md`；运行日志见 `logs/2026-12-20/`；复现脚本 `code/run_tests.sh`。
