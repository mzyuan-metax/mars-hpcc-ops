# block-sparse-attn 算子真卡测试结果（2026-12-20）—— 待测（测试 harness 受阻，根因已定位）

**环境**：Mars GPU 真机（单卡，CUDA_VISIBLE_DEVICES=1），HPCC 3.10.2.6，torch 2.13.0+mars（fa-venv + block_sparse_attn wheel `--target` 注入 + einops 0.8.2）
**入口**：`block_sparse_tests/{fwd,fwd_bwd}/test_correctness/full_test.py`（block-sparse-attn-mars-src）
**日志**：`../logs/2026-12-20/block-sparse-fwd-2026-12-20.log`、`block-sparse-fwdbwd-2026-12-20.log`

## 本轮状态：待测（harness 受阻，非算子缺口）

block-sparse 的 `full_test.py` 在当前 harness 下无法产出有效结果：

1. **直接运行**（`python full_test.py`）：rc=0 但**零输出**——测试文件无 `if __name__ == "__main__"` 块，直接运行只导入不执行。
2. **pytest 运行**：收集/用例阶段大面积 ERROR——根因为测试包 `__init__.py` 的相对导入 `from . import utils` 在 pytest 收集时报 `ImportError: attempted relative import with no known parent package`；`--import-mode=importlib` 亦未完全修复（用例仍于 setup 阶段报错）。

**定性**：测试 harness / 测试包打包问题（相对导入 + 缺脚本入口），**非 block_sparse_attn 算子能力缺口**。算子包本身可正常导入（wheel `--target` 注入成功）。

## 历史基线（来源 AGENTS.md）

- `block_sparse_tests/{fwd,fwdbwd}/full_test.py` → **432（fwd）+ 288（fwdbwd）passed**（迁移期真卡验证）。
- SM80 32-lane/16x8x16 → htcore 64-lane/16x16x16 执行模型重写（MMA atoms/warp 掩码/行归约/dropout/smem 重切分 13 项适配）。

## 待办（复现路径修复）

1. 测试包打包修复：`__init__.py` 相对导入改绝对导入，或以正确 rootdir/package 结构运行 pytest。
2. 或补 `full_test.py` 的 `__main__` 脚本入口（与 flash-prefill/sage 同模式）。
3. 修复后按历史基线 432+288 对拍。

## 备注

- 复现脚本 `../code/run_tests.sh` 已就绪；待 harness 修复后即可出数。
- 算子面盘点（块稀疏 attention fwd/fwdbwd、blockmask/掩码族/dropout）见 README。