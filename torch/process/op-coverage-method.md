# PyTorch 全算子覆盖测试——方法与过程

> 本文档记录 pytorch-mars 全算子覆盖测试的方法、环境与过程。
> 测试代码见 `../code/`，结果与日志见 `../results/`、`../logs/`。

## 1. 测试目标

对 pytorch-mars 每个发布版本（基线 = 对应官方 PyTorch tag），在 Mars GPU 真机上
**实际运行全部 aten 算子**（PyTorch 算子库全集），统计：

- 支持（执行成功）/ 不支持（干净报错 not-implemented 家族）/ 错误（合成输入局限）/
  跳过（schema 类型无法构造）/ 崩溃（段错误/卡死，poison 隔离）的数量与百分比；
- 区分「注册 CUDA kernel 的 GPU 算子」与「无 CUDA kernel 算子（CPU-only/复合算子）」
  两个口径；
- 输出每版本完整的支持清单与不支持清单（含报错信息）。

## 2. 测试方法（两层）

### T1 静态枚举

- `torch._C._dispatch_get_all_op_names()` 枚举全部注册算子，过滤 `aten::` 命名空间；
- `_dispatch_has_kernel_for_dispatch_key(op, "CUDA")` 标记注册了 CUDA kernel 的算子
  （逐算子记入结果的 `cuda` 字段）。

### T2 动态执行

对**每个** aten 算子：

1. 经 `torch.ops.aten.<op>._schema` 取 schema（`FunctionSchema.arguments`，
   `Argument.type/name/is_out/kwarg_only`）；
2. schema 驱动合成输入：
   - 类型解包：`Optional[X]`/`X?` 与 `List[X]`/`X[]` 泛型解包（pybind `str(type)`
     形式为 `Optional[Tensor]`/`List[int]`，非旧式 `Tensor?`/`int[]`）；
   - Tensor → 5 档 shape 预设：(3,3) / (3,) / () / (2,3,3) / (2,3,3,3)，fp32；
   - 名称启发式：index/label/target 类 → int64；mask/condition → bool；
     length → int64；scale → 1-D；grid → (2,3,3,2)；norm 族 weight/bias/running → 1-D；
     conv 族 weight → (3,3,3,3)；布尔输出算子 out → bool；long 输出算子 out → int64；
   - int 参数：dim 类 → 0（dim2 → 1，精确匹配优先）；groups → 1 等；
   - List[int]：dim 类 → [0,1]，其余 → [3]*len（长度 2/3/4 三档尝试，
     适配定长数组参数）；List[float] scale 类 → [1.0]*len；
   - Optional 参数：值模式失败后追加 None 模式（部分算子要求"缺省"语义）；
   - conv/attention/batch_norm/pool/interpolate/grid_sampler/ctc_loss 族：
     3D/4D 预设优先（输入维度契约）；
3. 调用约定：常规参数按 schema 顺序**位置传参**（规避 torch 2.0
   `ol(self=...)` 关键字与 `OpOverload.__call__` 绑定 self 的冲突），
   out/kwarg-only 参数按关键字传参；`torch.no_grad()` 下执行；
4. **逐算子 `torch.cuda.synchronize()`**：异步 kernel 错误（如量化仿真算子对合成输入
   越界访问导致 illegal memory access）落在元凶算子自身，粘性上下文错误不扩散；
5. 单算子 10s 超时（SIGALRM）。

### 分类判据

| 状态 | 判据 | 语义 |
|---|---|---|
| pass | 执行成功并产出结果 | 支持 |
| unsupported | not implemented / not supported / could not run / requires ... or later 家族 | 能力缺口（多为上游行为：Float 位运算、CPU-only 后端、量化张量等，非移植缺陷） |
| error | 其他运行时失败 | 合成输入局限（shape/dtype/复合契约），**非缺口定性**，逐条列出可人工复核 |
| timeout | 10s 超时 | 同上 |
| skip | schema 含无法构造的类型（Storage 等） | 不计 |
| poison | 段错误/卡死/上下文污染 | 隔离跳过，单独列出 |

## 3. 故障隔离与断点续跑

- JSONL 逐条落盘（flush 每条）+ marker 文件记录在飞算子；
- 进程崩溃/卡死 → wrapper 将 marker 算子加入 poison 名单并重跑（最多 80 轮），
  从断点继续，保证全量覆盖不中断；
- **看门狗**：JSONL 3 分钟无增长判定卡死（持 GIL 的 C 调用死循环，SIGALRM 不可中断），
  外部 kill -9 → poison → 续跑；
- **上下文污染防护**：illegal memory access 等粘性错误 → 立即退出（exit 43）→
  poison 元凶 → 干净恢复。

## 4. 运行方式

```shell
# 单版本（venv 映射在 run_all2.sh 内；OPCOV_DIR/OPCOV_SCRIPT 可覆盖）
OPCOV_DIR=/path/to/out OPCOV_SCRIPT=/path/to/op_coverage.py bash run_all2.sh <ver>
# 汇总（生成 OPS.md：总览表 + 每版本全清单）
python3 aggregate_opcov.py <results_dir> <out.md> <ver...>
```

## 5. 环境

- 硬件：Mars GPU（双卡）真机，HPCC 3.10.2.6 SDK；
- 每版本独立 venv（构建即测试环境，wheel = 发布产物）；
- 运行环境：`HPCC_PATH` 指向 SDK，`LD_LIBRARY_PATH` 含 SDK lib（hccl/hcdnn/hcblas 运行时）；
- 共享机器注意事项：其他负载（推理服务/并行构建）可致驱动队列瞬时争用
  （`htkwCreateQueueBlock` 重试），驱动重试后自愈，不影响结果分类。

## 6. 已知局限（诚实口径）

1. 合成输入为通用启发式，**backward/复合契约算子**（batch_norm backward、attention
   backward、CTC loss、interpolate 尺寸一致性等）需要算子特定输入契约，部分无法以
   通用合成输入跑通——计入 error（非缺口定性），逐条列出供人工复核；
2. fp32 单 dtype 口径（不含量化/dtype 矩阵）；
3. 单卡执行（分布式算子不在口径内，分布式另有 dist 测试套件覆盖）；
4. 无 CUDA kernel 的算子（CPU-only 后端如 mkldnn/xpu 变体）在 CUDA 张量上报
   not implemented 属预期（任何 CUDA 后端同样行为），单独口径统计。
