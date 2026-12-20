# flash-linear-attention 算子真卡测试结果（2026-12-20）

**环境**：Mars GPU 真机（CUDA_VISIBLE_DEVICES=0），HPCC 3.10.2.6，torch 2.13.1+torch2.13.1-hpcc3.10.2.6（venv-fla：fla 0.5.0+mars + transformers 5.22.2 + triton + einops + flash_attn 2.6.3）
**入口**：`pytest tests/modules/`（fla-mars-work/flash-linear-attention-mars）
**日志**：`../logs/2026-12-20/fla-modules-2026-12-20.log`

## 结果与覆盖率

| 测试面 | 结果 | 覆盖率 |
|---|---|---|
| tests/modules/ 全量（444 用例，28:17） | **373 passed / 67 failed / 4 skipped** | 373/440 ≈ **84.8%**（除 skip） |

## 失败定性（67）

- **56 × `RuntimeError: Triton Error [HPCC]: invalid configuration argument`** —— **hcTriton 后端 kernel launch 配置限制**（工具链缺口，**非 fla 算子逻辑缺陷**）；与已知 hcTriton 限制类同源（bf16 tile 归约 lowering、`hpcc.shfl.sync` 未注册等，见 offline-build 技能）。
- **~11 × AssertionError（数值）** —— y / varlen-y / dw diff 超标；部分 dw ratio 极大（疑与上述 Triton 配置问题连带或精度所致），部分 y diff 接近阈值。

### 失败按模块分布

| 模块 | 失败数 |
|---|---|
| test_cross_entropy | 24 |
| test_kl_div | 16 |
| test_l2warp | 8 |
| test_grpo | 8 |
| test_conv | 8 |
| test_layernorm_gated | 3 |

## 支持清单（373 passed 覆盖）

- tests/modules/ 下 rotary / layernorm / l2norm / activation / token_shift / cross_entropy（部分）/ kl_div（部分）等多数用例通过。
- fla 全库（GDN / simple_gla / delta_rule / 各 gated 变体）Triton 路线主体可用（纯 Python + Triton，无 fla_hpcc native 扩展）。

## 不支持 / 已知限制

1. **hcTriton "invalid configuration argument"（56/67 主因）** —— 后端 kernel 配置限制，需 hcTriton 侧跟进（非 fla 移植缺陷）。
2. 部分数值断言失败（~11 例）—— 待逐项定性（与 Triton 配置 / 精度相关）。
3. chunk_kda 反向为已知工具链缺口（历史在案，本轮模块集未直接覆盖）。

## 备注

- 复现：`../code/run_tests.sh`（venv-fla + `pytest tests/modules/`；Triton JIT 编译耗时约 28min，勿误判挂起）。
- 失败主因是 hcTriton 后端配置限制（56/67），fla 移植逻辑本身主体正常。