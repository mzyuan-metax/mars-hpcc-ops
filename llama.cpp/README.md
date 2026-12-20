# llama.cpp 测试结论与盘点

llama.cpp（llama.cpp → Mars HTHPCC）测试记录。结论**倒序排列（最新测试日期在前）**；
本轮先完成盘点，真卡测试结论以「待测」占位。
测试方法见 `process/method.md`；复现脚本见 `code/run_tests.sh`；原始数据见 `results/`、日志见 `logs/`。

## 盘点（2026-12-19）

**项目定位**：llama.cpp v1.2.0（上游 commit 7b923e60）→ Mars HTHPCC 栈：
`GGML_USE_HIP + GGML_USE_HPCC` 双宏 vendor shim（9 文件/309 行，仅 ggml/）；
llama 库（src/，227 文件）0 修改。
**对应移植仓库**：llama.cpp-mars（Mars 版本 `llama.cpp1.2.0-hpcc3.10.2.6`；
补丁原件 `mars/llama.cpp-hpcc-shim.patch`，可 git apply 到 pristine v1.2.0）。

### 算子面盘点（来源：AGENTS.md）

| 面 | 内容 |
|---|---|
| test-backend-ops 算子面 | GGML 算子全集在 HPCC 后端执行（`-b HPCC0 -b HPCC1 -b CPU`）——历史验证主口径 |
| 构建面 | 手工 htcc 路径：`mars/build.sh`（ggml + ggml-cuda + test-backend-ops）、`mars/build_llama.sh`（llama lib + gen_demo），无需 cmake；CMake 路径：`mars/build_cmake.sh`（虚拟 CUDA toolkit + nvcc shim 经 cu-bridge；产出 llama-cli/quantize/bench/perplexity/server） |
| 关键 flags | `-DGGML_USE_HIP -DGGML_USE_HPCC -DGGML_HIP_NO_VMM`、FA f16-f16 only、`-DLLAMA_ALL_WARNINGS=OFF`、`-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++`、`-DGGML_CUDA_ARCHITECTURES=80`；勿设 `CUCC_CMAKE_ENTRY=2` |
| 链接要点 | `$TKIT/lib64/libcudart.so*` 须指向 `libruntime_cu.so`（cucc 输出引用 `wcuda*` API）；改符号链接后删旧 `libggml-cuda.so*` 强制重链（ninja 不跟踪符号链接目标变化） |
| 模型管线 | HF→GGUF（`convert_hf_to_gguf.py --outtype f16`）→ Q4_K_M（`llama-quantize`）；`llama-server -m` 须指向具体 .gguf 文件；OpenAI API（/health、/v1/chat/completions）；Qwen3.5/Qwen4 thinking 模型直答需 `enable_thinking: false` |

### 测试命令与期望结果（已有验证数据，2026-12-19 实测）

| 门禁 | 入口 | 期望结果（历史验证数据） |
|---|---|---|
| 算子套件 | `test-backend-ops -b HPCC0 -b HPCC1 -b CPU` | 0 failures——**28015/28015 passed** |
| 一致性对拍 | 小模型 GPU vs CPU greedy 输出逐字节对比（stderr 与 stdout 分离） | byte-identical |
| e2e | `llama-server -m <Q4_K_M.gguf> -ngl 99` + OpenAI API + llama-bench | Qwen3.5-2B OK（thinking 关闭时输出正确）；Qwen4-35B-A3B OK，pp 59 / tg 29.4 t/s；llama-bench（Qwen4-35B-A3B）pp512 1472.84 t/s、tg128 30.54 t/s |

### 已知限制 / 不支持项（来源：AGENTS.md，3 项）

1. FlashAttention 仅 f16-f16 KV；
2. token_embd（q6_K）回退 CPU；
3. 无 VMM/graphs/NCCL。

### 真卡机环境

- **无 venv**（C++ 项目）；需 test-backend-ops 二进制 + 量化 GGUF
  （**二进制/模型路径待确认**）；
- SDK `/opt/hpcc`（3.10.2.6，`source /etc/profile.d/hpcc.sh`）；任何 import torch 的 python 前
  须 `export HPCC_PATH=/opt/hpcc`（mars torch 对其门控 `torch._inductor.config.hpcc`，否则 ImportError）；
- cmake/ninja 取自 pip venv；HF→GGUF 转换用 torch 环境（如 `~/omni035-venv`，torch 2.13+mars，
  `LD_LIBRARY_PATH=/opt/hpcc/lib:/opt/hpcc/ompi/lib:/opt/hpcc/htgpu_llvm/lib`）；
- Mars GPU 双卡真机。

### 测试状态

- **已有历史验证**：test-backend-ops 28015/28015；两模型 llama-server e2e + llama-bench（数据见上）。
- **待测**：本仓复测——确认二进制/模型路径后运行 `code/run_tests.sh`
  （env：`LLAMA_BIN`/`LLAMA_SERVER`/`GGUF`/`HPCC_PATH`/`OUTDIR`），
  结果按日期落 `results/<YYYY-MM-DD>/`、日志落 `logs/<YYYY-MM-DD>/`。

---

## 结论（2026-12-20 实测）

**结果**：test-backend-ops 全 GGML 算子面 **28015/28015 tests passed，3/3 backends passed（HPCC0 + HPCC1 + CPU），0 FAIL**。

**结论**：GGML 全算子族（GET_ROWS/CONV_3D/MUL_MAT/LIGHTNING_INDEXER 等）× 数据类型 × 形状组合在 Mars GPU 双后端 + CPU 参考全部通过，GPU 与 CPU 对拍一致；与历史基线一致。已知限制（FA f16-f16 KV、token_embd q6_K 回退 CPU、无 VMM/graphs/NCCL）见盘点。server e2e + llama-bench 为可选后续（真卡机已有 Qwen3-0.6B GGUF）。

覆盖率与已知限制详见 `results/2026-12-20/summary.md`；运行日志 `logs/2026-12-20/test-backend-ops-2026-12-20.log`；复现脚本 `code/run_tests.sh`。
