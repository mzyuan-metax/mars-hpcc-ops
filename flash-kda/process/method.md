# flash-kda 测试方法

> 测试代码见 `../code/run_tests.sh`，结果与日志见 `../results/`、`../logs/`。

## 1. 测什么（算子面）

`flash_kda.fwd`（KDA delta-rule 前向，vendored fla `fused_recurrent_kda` Triton
kernel）与 `get_workspace_size`（恒 0）。覆盖：

- nostate（B=1, T=128/512, H=2/4）；
- bf16 initial/final state（state `[N,H,V,K]`）；
- varlen（cu_seqlens [130,300]，B==1）；
- 门控极值扫描（g~N(0,8)）；
- `lower_bound=None` softplus 回退路径（pure-triton）。

输入构造对齐上游 test_fwd.py：q/k L2 归一化（fp32 normalize → bf16）、
v/g/beta bf16 randn、A_log=U(0,1)、dt_bias=U(0,1)、lower_bound=-5.0、
scale=1/sqrt(128)；固定种子可复现。

## 2. 怎么测

单入口 `tests/test_fwd_mars.py`：本树实现 vs 纯 torch 算法参考
（`tests/torch_ref_kda.py`，移植自上游 torch_ref）；可选 `KDA_VENDOR_SO`
启用厂商原生实现作第二参照同输入对比。

## 3. 判据（对齐上游 test_fwd.py 的 err_ratio = RMS diff / RMS ref 口径）

- vs torch 参考：err_ratio ≤ 1e-2（历史实测 ~4e-3）；
- vs 厂商 oracle：max_abs ≤ 5e-2 且 err_ratio ≤ 1e-2（历史实测 max_abs ≤4.9e-4，
  bf16 噪声级一致）；
- 全部用例输出有限、stderr 零 HCR 报错。
- 注意：厂商 oracle 对比使用 bf16 state 或无 state（厂商 fp32 state 路径有缺陷）。

## 4. 分类口径（与 torch 模板对应）

| 状态 | 判据 |
|---|---|
| 支持 | 执行成功且 err_ratio/max_abs 判据通过 |
| 不支持 | 契约校验拒绝（GVA、K≠V=128、varlen B≠1 等——按契约报错，记「不支持（按契约）」） |
| 错误 | 其他运行时失败（hcTriton 编译失败/launch 失败/NaN），逐条记录 |
| 跳过 | 未纳入覆盖面（大 shape H=96、chunked Triton 路径——工具链阻塞） |

## 5. 产物

- `results/<YYYY-MM-DD>/`：逐用例 JSONL（err_ratio/max_abs/判定）；
- `logs/<YYYY-MM-DD>/`：运行日志（含 stderr 扫描结果）。