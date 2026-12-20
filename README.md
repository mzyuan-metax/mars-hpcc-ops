# mars-hpcc-ops

Mars HTHPCC 平台 AI 框架测试记录仓库：存放各 AI 框架在 Mars GPU 上的**测试过程、测试代码、
测试日志、测试结果与结论**。

## 目录结构

每个 AI 框架一个目录（按上游框架名命名）：

```
mars-hpcc-ops/
├── README.md            ← 本文件
└── <框架目录>/          ← 每个 AI 框架/算子库一个目录（按上游名命名，共 28 个）
    ├── README.md        ← 盘点 + 结论：测试日期 + 测试结果（倒序，最新在前）
    ├── process/         ← 测试过程/方法文档
    ├── code/            ← 测试代码（复现脚本 run_tests.sh，无凭据）
    ├── logs/            ← 测试日志（按日期；已泛化 GPU 型号/内网路径）
    └── results/         ← 测试结果（按日期：summary.md 覆盖率 + 支持/不支持清单）
```

## 项目清单与测试状态（2026-12-19）

| 框架目录 | 对应移植仓库 | 算子面 | 测试状态（2026-12-19） |
|---|---|---|---|
| `torch/` | `pytorch-mars` | 全 torch.ops 命名空间算子（schema 驱动，逐命名空间分开统计） | 实测：2.0–2.15 各版本真机 100% 覆盖（3419–3657/版本）；aten 算子库 62-64%、GPU 原生层 67-71% |
| `flash-attention/` | `flash-attention-mars` | FA2 主包 fwd/bwd + 4 子包 | 实测通过：主包 4/4、子包 50/50 |
| `flash-attn-3/` | `flash-attn-3-mars` | FA3 公共 API（forward-only） | 实测通过：32/32 |
| `flash-kda/` | `flash-kda-mars` | KDA fwd（fla 路线） | 实测通过：ALL PASS（err_ratio<1e-2） |
| `flash-mla/` | `flash-mla-mars` | paged decode 注意力 | 实测通过：384/385（1 为 harness fixture 缺陷） |
| `mamba-ssm/` | `mamba-ssm-mars` | selective_scan + Mamba/Mamba2 | 实测通过：ALL PASS |
| `qwen-sparse-attn/` | `qwen-sparse-attn-mars` | QSA 稀疏分页 GQA 注意力 | 实测通过：ALL PASS |
| `fast-hadamard-transform/` | `fast-hadamard-transform-mars` | Walsh–Hadamard 变换 | 实测通过：51/51（无已知限制） |
| `flagtree/` | `flagtree-mars` | FlagTree mars 后端 kernel 面 | 实测通过：8/8（vs 参考+厂商 wheel） |
| `apex/` | `apex-mars` | 融合算子/优化器（12 扩展） | 实测通过：6/6（fast_layer_norm 工具链约束 SKIP） |
| `torchvision/` | `torchvision-mars` | 三扩展（_C/image/video_reader） | 实测 7/9（decode_jpeg 符号未导出、ffmpeg 缺 X11 库） |
| `torchaudio/` | `torchaudio-mars` | 8 个 .so（CUCTC/sox/torio/核心） | 实测 4/6（sox 后端、wav IO 后端为已知/环境） |
| `triton/` | `triton-mars` | mars codegen 后端 | 实测：编译面通过（数值 kernel 按历史基线） |
| `tvm/` | `tvm-mars` | hpcc 后端（TIR→htcc→hc_runtime） | 实测：0.18 探针通过（完整套件历史 126） |
| `tvm-ffi/` | `tvm-ffi-mars` | FFI/DLPack 类型层 | 实测：导入通过（0.1.11+mars） |
| `hcoplib/` | `hcoplib` | 推理算子库 6 扩展模块 | 待排查：pytest 被脚本式测试阻断（包导入正常，历史 14/14） |
| `flash-prefill/` | `flash-prefill-mars` | 块稀疏 prefill 前向 | 待排查：2 用例 ERROR（历史 7/7） |
| `flash-moba/` | `flash-moba-mars` | MoBA attention + fused topk | 待排查：测试挂起（历史 54/54+128/128） |
| `tileops/` | `tileops-mars` | spec 驱动算子库 | 待排查：测试挂起（历史 271/1/1） |
| `block-sparse-attn/` | `block-sparse-attn-mars` | 块稀疏 attention fwd/fwdbwd | 待测：harness 根 `__init__.py` 相对导入受阻（根因已定位；历史 432+288） |
| `causal-conv1d/` | `causal-conv1d-mars` | causal_conv1d fwd/bwd/update | 待测：需装环境（历史 9404） |
| `flash-linear-attention/` | `flash-linear-attention-mars` | fla 全库（Triton） | 实测 373/67/4（≈84.8%）；失败主因 hcTriton 后端配置限制（非 fla 缺陷） |
| `sageattention/` | `sageattention-mars` | SageAttention 量化注意力 | 待测：需装环境（历史 53/53） |
| `tilelang/` | `tilelang-mars` | tilelang.hpcc 后端编译面 | 待测：需装环境（经 tileops 历史 271） |
| `sglang/` | `sglang-mars` | 推理算子栈（JIT/Triton/hcoplib） | 待测：e2e 模型仅配置无权重（历史 /generate PASS） |
| `vLLM/` | `vLLM-mars` | 推理算子栈（hcoplib/hctlassEx） | 基础导入探针 PASS（vllm 0.35.0+empty + vllm_mars）；生成 e2e 需真实权重 |
| `vllm-omni/` | `vllm-omni-mars` | 多模态插件（thin adapter） | 待测：e2e 模型仅配置无权重 + AGENTS 缺失（历史 200+b64） |
| `llama.cpp/` | `llama.cpp-mars` | test-backend-ops 全 GGML 算子面 | 待测：需二进制/GGUF（历史 28015/28015） |

> 状态口径：**实测通过** = 本轮真卡测试全部/主要用例通过；**实测（含缺口）** = 通过但存在环境/已知限制项；
> **待排查** = 本轮测试执行异常（harness/挂起），非算子缺口定性，复现与排查项见各 `results/2026-12-19/summary.md`；
> **待测** = 本轮未执行（需装环境/模型/二进制），盘点 + 复现脚本 + 历史基线已就绪。

## 测试约定

- 每轮测试以**日期**为结果/日志子目录（`results/<YYYY-MM-DD>/`、`logs/<YYYY-MM-DD>/`）；
- 框架目录 `README.md` 记录该框架全部测试的**结论**（日期 + 结果摘要），**倒序排列，
  最新测试日期在前**；
- 测试方法与环境见各框架 `process/` 文档；原始数据（逐算子 JSONL + 汇总）见 `results/`；
- 结论口径：支持/不支持/错误/跳过/崩溃五类，区分 GPU 注册算子与非 GPU 算子两个口径，
  错误与跳过项逐条列出供人工复核。

## 免责声明

本仓库内容为 Mars HTHPCC 平台测试记录，按"现状"提供，不作任何明示或默示担保。
测试数据基于特定软件栈版本与硬件环境，实际表现可能因环境差异而不同。
问题反馈与联系：labelnet@foxmail.com。
