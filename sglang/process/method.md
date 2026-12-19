# sglang 测试方法

> 测试代码见 `../code/run_tests.sh`，结果与日志见 `../results/`、`../logs/`。

## 1. 测什么（算子面）

- sglang 是**推理 serving 栈**，无 torch 式单算子覆盖口径；被测面 = 服务链路：
  依赖安装 → import → http_server → launch → model load → `/generate` / `/v1/chat/completions`；
- forward 路径端到端经过 triton-mars kernel（attention / GDN 线性注意力 / 归一化）与
  hcoplib sgl_kernel——算子级正确性由 e2e 生成质量 + triton 交叉套件间接覆盖。

## 2. 怎么测

| 层 | 入口 | 说明 |
|---|---|---|
| import 探针 | `code/run_tests.sh` 内联 | `import sglang` + 版本 |
| 生成 e2e | 可选层（`SGLANG_E2E=1` + `SGLANG_MODEL`/`TP`） | `sglang.launch_server` 后台起服（必需旗标/环境变量见 README）→ 端口等待 → POST `/generate` → 校验非空文本 → 杀进程 |

## 3. 判据

- e2e：HTTP 200 + 生成文本非空；temp 0 下确定性（复跑一致）为加分判据；
- 起服失败先核对必需设置五件套（见 README），再定性；
- 非致命回退（个别 JIT CUDA helper 编译失败 → Triton/torch 回退）记录不判失败。

## 4. 分类口径（与 torch 模板对应）

| 本项目状态 | torch 模板五类 | 说明 |
|---|---|---|
| pass | 支持 | e2e 通过 |
| error | 错误 | 起服/请求失败（日志逐条） |
| unsupported | 不支持 | 明确不支持路径（flashinfer 后端等）单列 |
| skip | 跳过 | 未配置 e2e 层（单列） |
| 已知限制 | —（单列） | 64KB smem、JIT 回退等 AGENTS.md 登记项 |
| poison | 崩溃 | 段错误/卡死/驱动争用不自愈（隔离单列） |

## 5. 环境

- `~/sglang-venv`（Python 3.12，torch 2.13.0+mars，离线 wheelhouse）；
- `HPCC_PATH`/`LD_LIBRARY_PATH`（ompi/lib + torch/lib）/`CUDA_HOME`（cu-bridge）；
  venv bin 必须在 PATH（triton JIT 调 ninja）；跑前 `ht-smi` 确认 GPU 空闲。
