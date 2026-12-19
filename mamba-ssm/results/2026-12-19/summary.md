# mamba-ssm 算子真卡测试结果（2026-12-19）

**环境**：Mars GPU 真机（双卡，CUDA_VISIBLE_DEVICES=0），HPCC 3.10.2.6，torch 2.13.0+mars3.10.2.6
**入口**：`python mars_verify.py`（venv-mamba，源码树 mamba-ssm-mars-src）
**日志**：`../logs/2026-12-19/mamba-ssm-2026-12-19.log`

## 结果与覆盖率

| 测试面 | 结果 | 覆盖率 |
|---|---|---|
| selective_scan fwd/bwd（fp32/fp16/bf16，含 multi-chunk seqlen） | 全 PASS | 100% |
| causal_conv1d（外部 causal-conv1d-mars 包）fwd/update | 全 PASS | 100% |
| Mamba / Mamba2 模块端到端 fwd+bwd | 全 PASS（RESULT: ALL PASS） | 100% |

## 支持清单（本轮实测通过）

- `selective_scan_fn` / `mamba_inner_fn` 融合路径：fp32/fp16/bf16 前向与反向，多 chunk seqlen。
- causal_conv1d fwd / update（依赖 causal-conv1d-mars）。
- Mamba、Mamba2 模块：前向输出形状正确（如 (2,32,64)）、反向梯度、fp16 前向。

## 不支持 / 已知限制（来源 AGENTS.md，平台数值类）

1. `mamba_inner_fn` fp32 边际（个别用例临界）。
2. fp16/bf16 dA 随 seqlen 增长（数值累积，平台特性）。
3. SSD varlen bf16 边际。
   （以上为已知口径，非本轮新增失败；历史基线 selective_scan 12/12、mars_verify 102/102。）

## 备注

- 复现：`../code/run_tests.sh`（运行目录不得遮蔽安装包；VENV/TREE/HPCC_PATH/OUTDIR 可覆盖）。
- 版本戳 MAMBA_LOCAL_VERSION；ninja PATH 要求见 AGENTS.md。