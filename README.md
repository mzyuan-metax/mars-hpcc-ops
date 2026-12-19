# mars-hpcc-ops

Mars HTHPCC 平台 AI 框架测试记录仓库：存放各 AI 框架在 Mars GPU 上的**测试过程、测试代码、
测试日志、测试结果与结论**。

## 目录结构

每个 AI 框架一个目录（按上游框架名命名）：

```
mars-hpcc-ops/
├── README.md            ← 本文件
└── torch/               ← pytorch-mars（PyTorch on Mars HTHPCC）
    ├── README.md        ← 结论：测试日期 + 测试结果（倒序，最新在前）
    ├── process/         ← 测试过程/方法文档
    ├── code/            ← 测试代码
    ├── logs/            ← 测试日志（按日期）
    └── results/         ← 测试结果（按日期：原始数据 + 汇总）
```

| 框架目录 | 对应移植仓库 | 说明 |
|---|---|---|
| `torch/` | `pytorch-mars` | PyTorch 全算子覆盖测试（2.0–2.15 各版本真机实测） |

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
