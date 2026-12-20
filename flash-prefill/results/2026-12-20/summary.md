# flash-prefill 算子真卡测试结果（2026-12-20）

**环境**：Mars GPU 真机（单卡，CUDA_VISIBLE_DEVICES=1），HPCC 3.10.2.6，torch 2.13.0+mars（venv-prefill + PYTHONPATH 借 fa-venv torch）
**入口**：`python tests/test_flash_prefill_mars.py`（**脚本模式**；flash-prefill-mars-src）
**日志**：`../logs/2026-12-20/flash-prefill-2026-12-20.log`

## 结果与覆盖率

| 测试面 | 结果 | 覆盖率 |
|---|---|---|
| 块稀疏 prefill 前向（native + varlen，dense 参考对拍） | **5/5 ALL PASS** | 100% |

逐用例（max|diff| 均在 atol 内）：
- `native_forward` fp16 GQA（B=1 S=256 Hq=8 Hk=2 D=128）：max|diff|=1.95e-3（atol=0.02）。
- `varlen` fp16 seq0(len=384)/seq1(len=256)：max|diff|=9.77e-4（atol=0.02）。
- `varlen` bf16 seq0/seq1：max|diff|=7.81e-3（atol=0.05）。

## 此前「2 ERROR」根因（已澄清，非算子缺口）

测试函数 `test_native(dtype, …)` / `test_varlen(dtype, …)` 为**脚本式**（裸 `dtype` 参数）——pytest 将其误解析为 fixture，报 `fixture 'dtype' not found`。正确入口是**脚本模式**（`__main__` 依次跑 5 用例并打印 ALL PASS）。本轮按脚本模式运行 → 5/5 全过。

## 支持清单（本轮实测通过）

- native 前向（fixed-length，含 GQA）：fp16，vs dense 参考一致。
- varlen 前向（变长，cu_seqlens）：fp16/bf16，vs dense 参考一致。
- 4 类 Triton kernel（native/varlen 前向路径）经 hcTriton 后端执行。

## 不支持 / 已知限制（来源 AGENTS.md）

1. hcTriton 后端缺口需规避（dense 参考对拍口径）。
2. 纯 Python + hcTriton（无原生扩展）；隔离 venv 安装口径。
3. 仅前向（prefill）；解码路径不在本算子面。

## 备注

- 复现：`../code/run_tests.sh`（**脚本模式**运行；BASE_VENV 处理 PYTHONPATH 借 host torch）。
- 历史基线 7/7（旧版用例数）；本轮脚本模式 5 用例全过。