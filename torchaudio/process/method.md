# torchaudio 测试方法

> 对齐 mars-hpcc-ops 约定（见 `../../README.md`；口径基准：`../../torch/process/op-coverage-method.md`）。
> 本轮为盘点轮，方法在真卡测试执行时生效。

## 1. 测试对象与算子面

- 对象：`torchaudio-mars`（上游 pytorch/audio 2.4.1）构建产出的 wheel（Mars HTHPCC 栈，
  cu-bridge cmake 入口；8 个 .so：核心/sox/CUCTC/torio-ffmpeg）。
- 算子面：CUCTC GPU 解码（libctc_prefix_decoder）、wav IO、sox effects（speed/gain）、
  kaldi fbank、functional.resample、torio ffmpeg 后端。

## 2. 测试命令与判据

| 项 | 命令 | 判过标准（AGENTS.md 历史口径） |
|---|---|---|
| 功能验证 | `CUDA_VISIBLE_DEVICES=0 python test_torchaudio_mars.py` | **6/6 通过** |

判读规则（逐项判过标准见 README §3 表）：
- **主口径 = 6/6**；CUCTC 项为 GPU 解码核心判据（vs 纯 torch CTC 贪心参考，token 序列
  完全一致，2/2 样本）；
- **sox 项前置条件**：环境提供真实 `libsox.so`（仓库内为链接 stub，运行调用会段错误）。
  未提供 `SOX_LIB_DIR` 时 sox 项记 SKIP/环境缺失，**不计移植缺口**（官方发行 wheel
  同样依赖环境提供 libsox）；
- wav 往返 max|diff| < 1e-4（历史 3.0e-8，余量充足）；
- 扩展加载预检只查核心两件（`_torchaudio`/`_torchaudio_sox` 可加载 ≠ sox 可运行，
  stub 加载成功但调用崩溃是已知形态）。

## 3. 与 torch 模板口径的对应

| torch 模板状态 | 本项目映射 |
|---|---|
| pass | 验证项达判过标准 |
| unsupported（预期行为） | 视频解码扩展（pyav/torchcodec 后端，构建机无依赖未构建） |
| error（非缺口定性） | sox 项在缺真实 libsox.so 环境下的失败/SKIP（环境依赖，非移植缺陷）；OpenMP 关闭为构建口径（cmake 4.x 兼容） |
| skip | sox 项（SOX_LIB_DIR 未设时） |
| poison | sox stub 被真实调用时的段错误（**测试规程禁止**：未提供真实 libsox.so 前不得触发 sox 调用路径） |

## 4. 环境

- Mars GPU 真机，HPCC SDK 3.10.2.6；单卡（`CUDA_VISIBLE_DEVICES=0`）。
- Python 环境：**无专属 venv**——测试前需构建 wheel 并安装到目标环境；构建关键 env：
  `USE_OPENMP=0`（cmake 4.x）、`CUCC_CMAKE_ENTRY=2`、`FFMPEG_ROOT`、
  `TORCHAUDIO_SOX_SRC_DIR`（离线 sox 源码）。
- sox 运行依赖：真实 `libsox.so`（`SOX_LIB_DIR` → `LD_LIBRARY_PATH` 或 `torchaudio/lib/`）。
- 运行注意：`LD_LIBRARY_PATH` 含 SDK `ffmpeg/lib`(+thirdparty)、`htgpu_llvm/lib`、`lib`、
  `ompi/lib` + venv 内 `torch/lib`（脚本自动拼装）。
- 验证脚本来源：`torchaudio-mars` 源码仓根 `test_torchaudio_mars.py`（`REPO_DIR` 指定）。

## 5. 产物落盘

- `results/<日期>/torchaudio.jsonl`（整轮一行含 sox 前置条件状态 + 判过项明细提取）；
- `logs/<日期>/test_torchaudio_mars-*.log`（完整运行日志）；
- 6 项逐条 PASS/FAIL/SKIP 从日志提取入汇总，README 顶部倒序补结论。
