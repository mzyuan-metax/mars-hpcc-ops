# flash-moba 算子真卡测试结果（2026-12-19）—— 测试执行挂起（待排查）

**环境**：Mars GPU 真机（双卡，CUDA_VISIBLE_DEVICES=0），HPCC 3.10.2.6，torch 2.13.0+mars3.10.2.6（venv-moba + PYTHONPATH 借 fa-venv torch）
**入口**：`pytest tests/`（flash-moba-mars-src）
**日志**：`../logs/2026-12-19/flash-moba-2026-12-19.log`（空——挂起无输出）

## 本轮结果：测试执行挂起（非算子缺口定性）

`pytest tests/`（PYTHONPATH 借 fa-venv torch）启动后**挂起**：进程 CPU 0%、GPU 空闲、日志无输出（`| tail` 缓冲 + 未产生结果），超过 5 分钟无进展 → 手动终止。

**定性**：测试执行挂起（疑似 JIT 编译等待、Triton kernel 编译死锁、或 PYTHONPATH 混环境初始化问题），**非算子能力缺口定性**；需逐套件定位。

## 历史基线（来源 AGENTS.md）

- attention fwd+bwd：**54/54**；fused topk：**128/128**；triton mean-pool（bf16 预期 FAIL，hcTriton codegen）。
- SM80→htcore 64-lane/16x16x16 执行模型适配；行统计跨 lane 归约；gather tensor 替代方案（SDK cute 缺 make_gather_tensor）。

## 待排查项（复现路径）

1. 逐套件运行定位挂起点（`pytest tests/test_<suite>.py -v` 单独跑 + 超时）。
2. 确认 mean-pool bf16 预期 FAIL 项（hcTriton codegen，非缺口）。
3. BASE_SITE_PACKAGES 借 torch 的混环境初始化是否致挂起（尝试 venv-moba 固化 torch）。

## 备注

- 复现：`../code/run_tests.sh`（需 BASE_SITE_PACKAGES 借 torch）。