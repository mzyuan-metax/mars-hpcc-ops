# llama.cpp 测试方法

> 测试代码见 `../code/run_tests.sh`，结果与日志见 `../results/`、`../logs/`。

## 1. 测什么（算子面）

- **test-backend-ops 算子面**：GGML 算子全集在 HPCC 后端（HPCC0/HPCC1 双卡 + CPU 对照）执行——
  这是本项目的主口径（与 torch 的 aten 全算子覆盖口径最接近）；
- 一致性对拍：小模型 GPU vs CPU greedy 输出逐字节对比；
- e2e：llama-server OpenAI API 生成 + llama-bench 性能记录。

## 2. 怎么测

| 层 | 入口 | 说明 |
|---|---|---|
| 算子套件 | `code/run_tests.sh` 驱动 `test-backend-ops -b HPCC0 -b HPCC1 -b CPU` | 全量执行，rc + 计数落 JSONL |
| 一致性对拍 | 人工/脚本：小模型 GPU vs CPU greedy（stderr 分离） | byte-identical 判据 |
| e2e | 可选层（`LLAMA_SERVER` + `GGUF`） | 后台起服 → /health 等待 → 一次 chat completions → 杀进程 |

## 3. 判据

- 算子套件：**0 failures**（历史基线 28015/28015）；任何 failed 项逐条落日志；
- 一致性对拍：GPU 与 CPU greedy 输出逐字节一致；
- e2e：HTTP 200 + 生成内容正确（thinking 模型需 `enable_thinking: false` 再判直答）；
  llama-bench 数字只记录不判定。

## 4. 分类口径（与 torch 模板对应）

| 本项目状态 | torch 模板五类 | 说明 |
|---|---|---|
| pass | 支持 | test-backend-ops 用例通过 |
| error | 错误 | 用例失败（逐条） |
| unsupported | 不支持 | 回退/未支持项（如 token_embd q6_K 回退 CPU）单列 |
| skip | 跳过 | 不适用用例（单列） |
| 已知限制 | —（单列） | FA f16-f16 KV、无 VMM/graphs/NCCL 等登记项 |
| poison | 崩溃 | 段错误/卡死（隔离单列） |

## 5. 环境

- 无 venv（C++ 项目）；test-backend-ops 二进制 + 量化 GGUF 路径**待确认**（脚本经
  `LLAMA_BIN`/`LLAMA_SERVER`/`GGUF` 注入）；
- SDK `/opt/hpcc`（3.10.2.6）；python 侧任何 import torch 前先 `export HPCC_PATH`；
- 构建：手工 htcc（`mars/build.sh`）或 CMake + cu-bridge（`mars/build_cmake.sh`）；
  链接层 `libcudart.so*`→`libruntime_cu.so` 符号链接与重链注意事项见 README。
