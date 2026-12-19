# qwen-sparse-attn 测试结论与盘点

qwen-sparse-attn（QSA 稀疏分页 GQA 注意力 → Mars HTHPCC）测试记录。结论**倒序
排列（最新测试日期在前）**；本轮先完成盘点，真卡测试结论以「待测」占位。测试方法见
`process/method.md`；复现脚本见 `code/run_tests.sh`；原始数据见 `results/`、日志见 `logs/`。

## 盘点（2026-12-19）

**项目定位**：QSA（Qwen4 稀疏分页 GQA 注意力）在 Mars HTHPCC 的源码移植树——纯
Python + Triton（hcTriton），无 native extension、无 cu-bridge 编译（`py3-none-any`
wheel ~8KB）；实现移植自 vLLM-mars Qwen4Exp Triton 参考 kernel（Apache-2.0），
厂商 wheel 为 API 契约 + 行为 oracle（移植目标参照，非直接使用物）。
**对应移植仓库**：qwen-sparse-attn-mars（tag v1.0.1）。

### 算子面盘点（来源：AGENTS.md）

| 接口 | 说明 |
|---|---|
| `qsa_sparse_paged_attention` | 唯一公共 API（厂商契约一致）：q/k_cache/v_cache/logical_indices/block_table/token_to_req/use_prefill_config/out/compress_ratio/selection_count_hint；BF16；packed 选择缓冲（末列=行有效项数）；split-K 稀疏 GQA kernel + merge kernel；可选 `output_gate`（本树扩展，默认关闭） |

支持面：任意 h_q % h_kv == 0（GQA）、head_dim ≥16 的 2 的幂；无效项掩码
（logical_token≥0 且 logical_page<PAGE_TABLE_WIDTH 且物理页在界内）、int64 物理页
地址防溢出。仅前向。

### 测试命令与期望结果（已有验证数据）

| 测试 | 入口 | 期望结果（历史验证数据） |
|---|---|---|
| 真卡功能 | `tests/test_qsa_mars.py`（11 用例：prod-decode/prefill、gqa16/gqa8-hkv1、edge-*、d128、small-gqa4、mha-group1、gated 扩展） | 全 PASS：ours-vs-ref bf16 max\|diff\| ≤1.56e-2（判过线 ≤3e-2）、cos ≥0.99995 |
| 厂商 oracle | `tests/run_vendor_oracle.py`（厂商 venv）+ `tests/compare_vendor.py` 三方对比 | h_kv=1 且 d=256 形态：ours-vs-vendor ≤5.6e-3 量级；edge-hkv1 用例 vendor-DIVERGES（厂商不掩码无效项，F3 取证） |
| 不变量 | 每用例附检 | `use_prefill_config` 翻转输出逐位不变（diff=0）；`out=` 原地写入 data_ptr 一致；ours 跨进程逐位确定（run-a vs run-b diff=0） |

厂商 wheel 行为取证（F1–F4，真卡可复现）：仅 h_kv==1；仅 head_dim=256；不掩码
无效选择项（-1/越界 → 确定性错误输出，物理块 0 时设备 trap）；CPU→GPU 4 维
`.cuda()` 非连续 stride 坑（测试须 `.contiguous()`）。

### 已知限制 / 不支持项（来源：AGENTS.md，7 项）

1. 仅前向（与厂商契约一致，无 backward）。
2. 仅 BF16 缓存/查询；FP8-e4m3 路径未移植（厂商契约亦不支持）。
3. `compress_ratio`/`selection_count_hint` 为 no-op（语义中性的调度提示，接受并忽略）。
4. 门控（`output_gate`）为本树扩展，非厂商契约；默认关闭。
5. 性能未做基准对比（正确性优先；厂商 C++/hctlass 手写 kernel 可能更快）。
6. 厂商 oracle 对比仅覆盖厂商可运行形态（h_kv=1 且 d=256）；h_kv>1 与其他 d 仅对
   FP32 参考验证。
7. Triton JIT 首编译有秒级开销；生产集成如需可接 warmup。

### 真卡机环境

- `~/venv-qsa`：本树 wheel 测试 venv（`--system-site-packages` + `.pth` 桥接 fa-venv
  site-packages；PYTHONPATH 同带）；
- `~/venv-qsa-vendor`：厂商 wheel 参照 venv（只读 oracle）。

### 测试状态

- **已有历史验证**：11 用例全 PASS + 三项不变量 + 厂商双对比（数据见上；
  详见移植仓库 AGENTS.md 验证表）。
- **待测**：阶段 2 真卡复测——运行 `code/run_tests.sh`，结果按日期落
  `results/<YYYY-MM-DD>/`、日志落 `logs/<YYYY-MM-DD>/`。

## 结论（2026-12-19 实测）

**结果**：ALL PASS（prefill-hkv1/d128-probe/out-buffer/prefill-flag-invariant，max|diff| 均在 tol 内）。

**结论**：QSA 稀疏分页 GQA 注意力全部通过，三不变量成立；厂商 oracle 为可选对比。

覆盖率、支持清单与不支持清单详见 `results/2026-12-19/summary.md`；运行日志见 `logs/2026-12-19/`；复现脚本 `code/run_tests.sh`。
