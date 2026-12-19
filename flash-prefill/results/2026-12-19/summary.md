# flash-prefill 算子真卡测试结果（2026-12-19）—— 测试执行异常（待排查）

**环境**：Mars GPU 真机（双卡，CUDA_VISIBLE_DEVICES=0），HPCC 3.10.2.6，torch 2.13.0+mars3.10.2.6（venv-prefill + PYTHONPATH 借 fa-venv torch）
**入口**：`pytest tests/test_flash_prefill_mars.py`（flash-prefill-mars-src）
**日志**：`../logs/2026-12-19/flash-prefill-2026-12-19.log`

## 本轮结果：测试执行异常（非算子缺口定性）

- venv-prefill 无 torch（仅 flash_prefill 包）→ 加 `PYTHONPATH=<fa-venv>/site-packages` 借 torch 后，torch 可导入、测试可收集。
- 但 `test_native` / `test_varlen` 两用例 **ERROR**（2 errors，tests/test_flash_prefill_mars.py:75 附近）——用例执行期报错（非收集错误），需看完整 traceback 定位（疑似 native kernel 调用或参考实现比对环节）。

**定性**：测试环境（venv 缺 torch，需 PYTHONPATH 桥接）+ 用例执行报错，**尚不能定性为算子缺口**；需取完整 traceback 复核。

## 历史基线（来源 AGENTS.md）

- `tests/test_flash_prefill_mars.py` → **7/7 PASS**（dense 参考对拍；native + varlen 前向，4 类 Triton kernel）。
- 纯 Python + hcTriton；PYTHONPATH 必须带 host venv site-packages（AGENTS.md 已知）。

## 待排查项（复现路径）

1. 取 test_native/test_varlen 完整 traceback（`pytest tests/test_flash_prefill_mars.py -v --tb=long`）。
2. 确认 hcTriton 后端缺口规避项是否影响本轮（AGENTS.md：dense 参考对拍 + 后端缺口规避）。
3. venv-prefill 建议固化 torch 依赖（或 --system-site-packages 指向 host venv）。

## 备注

- 复现：`../code/run_tests.sh`（BASE_VENV 处理 PYTHONPATH）。