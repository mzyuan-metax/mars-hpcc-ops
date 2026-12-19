# torchaudio 测试结论

torchaudio（pytorch/audio 2.4.1 Mars HTHPCC 适配版）测试记录，**倒序排列（最新测试日期在前）**。
测试方法与环境详见 `process/method.md`；原始数据与汇总见 `results/`；运行日志见 `logs/`。

## 测试状态

| 轮次 | 日期 | 状态 |
|---|---|---|
| 真卡算子测试（本 OPS 轮） | — | **待测**（本轮仅盘点，复现脚本已就绪） |
| 历史验证（移植期，AGENTS.md 记录） | 移植期真卡实测 | **6/6 通过**（扩展加载/CUCTC 解码/wav 往返/sox effects/kaldi fbank/resample；sox 项需环境真实 libsox.so） |

## 结论（2026-12-19 实测）

**结果**：4/6 PASS（kaldi fbank、functional.resample、CUCTC GPU 解码、核心扩展）。

**结论**：2 项 FAIL：wav roundtrip 缺音频 IO 后端、sox effects 缺真实 libsox（仓内 stub，已知限制）——均环境/已知，非核心算子缺口。

覆盖率、支持清单与不支持清单详见 `results/2026-12-19/summary.md`；运行日志见 `logs/2026-12-19/`；复现脚本 `code/run_tests.sh`。

## 盘点（2026-12-19，未产生测试结论）

> 事实来源：`torchaudio-mars` 仓库 `AGENTS.md`（main 分支，2026-12-19 拉取）。

### 1. 项目定位

PyTorch [torchaudio](https://github.com/pytorch/audio) **2.4.1** 面向 Mars HTHPCC
（hpcc）软件栈的适配版本：音频算子/IO/CUCTC GPU 解码/torio ffmpeg 后端，编译链
`nvcc/gnu → cu-bridge(cucc) → htcc`（cmake 走 cu-bridge 入口 `CUCC_CMAKE_ENTRY=2`）。
Mars 版本标识：`torchaudio2.4.1-hpcc3.10.2.6`；wheel 版本 = version.txt +
`+mars<ver>`（`AUDIO_BUILD_HPCC_VERSION` 注入）。

- **对应移植仓库**：`torchaudio-mars`

### 2. 算子面盘点（8 个 .so 产物）

| 扩展/库 | 算子面 |
|---|---|
| `_torchaudio.so` / `libtorchaudio.so` | 核心 C++ 扩展（functional/IO 后端链接层） |
| `libctc_prefix_decoder.so` / `pybind11_prefixctc.so` | **CUCTC GPU 解码**（CTC prefix scoring，GPU 张量解码） |
| `_torchaudio_sox.so` / `libtorchaudio_sox.so` | sox effects/io 后端（**链接 stub**，运行需真实 libsox.so） |
| `_torio_ffmpeg.so` / `libtorio_ffmpeg.so` | torio ffmpeg 后端（音频解码，SDK ffmpeg，single 路径不联网） |

Python API 面：`torchaudio.functional`（resample、kaldi fbank 等）、`torchaudio.io`
（CUCTC 解码、wav 读写）、`torchaudio.sox_effects`（speed/gain 等）、torio ffmpeg 流。

构建关键 env：`USE_OPENMP=0`（**cmake 4.x 必须**：FindOpenMP 对 CUDA 探测 OpenMP_CUDA，
cucc 无法通过）、`FFMPEG_ROOT=$HPCC_PATH/ffmpeg/`、`TORCHAUDIO_SOX_SRC_DIR`（离线构建
跳过 sox 网络下载）、`CUCC_TARGETS` 指定目标架构。

### 3. 测试命令与期望结果

| 项 | 命令 | 期望（历史验证，AGENTS.md） |
|---|---|---|
| 功能验证脚本 | `CUDA_VISIBLE_DEVICES=0 python test_torchaudio_mars.py` | **6/6 通过** |

验证项与判过标准（历史实测）：

| 项目 | 判过标准 | 历史实测 |
|---|---|---|
| 扩展加载（libtorchaudio + libctc_prefix_decoder） | 无异常 | PASS |
| CUCTC GPU 解码 vs 纯 torch CTC 贪心参考 | token 序列完全一致 | PASS（2/2 样本一致） |
| wav 往返（save→load） | 采样率一致、max\|diff\| < 1e-4 | 3.0e-8 |
| sox effects（speed/gain） | 采样率 16000→12800、数值有限 | PASS |
| kaldi fbank | 形状 (T,23)、有限 | PASS |
| functional.resample | 形状 (1,8000)、有限 | PASS |

复现脚本：`code/run_tests.sh`（sox 项需 `SOX_LIB_DIR` 指向环境真实 libsox.so 所在目录，
缺失时 sox 项记 SKIP）。

### 4. 已知限制 / 不支持项

1. **sox effects / sox io 后端依赖环境真实 `libsox.so`**：仓库内 `third_party/sox/` 的
   `libsox.so` 是**仅用于链接的 stub**（全部函数返回 -1/NULL），运行时调用会段错误。
   真实 libsox 需用与头文件同版本的 sox 源码构建（官方发行 wheel 同样依赖环境提供）。
2. **视频解码扩展**（pyav/torchcodec 后端）未构建（构建机无对应依赖）。
3. **OpenMP 关闭构建**：cmake 4.x 下 `USE_OPENMP=0`（FindOpenMP 的 CUDA 探测与 cucc
   不兼容）；CPU kernel 无 OpenMP 并行（torch 侧并行不受影响）。

### 5. 真卡机环境（2026-12-19 现状）

- **无专属 venv**：需现场构建（`python setup.py bdist_wheel`，8 个 .so 产物）；构建
  关键 env 见 §2；离线构建需本地 sox-14.4.2 源码（`TORCHAUDIO_SOX_SRC_DIR`）。
- 硬件：Mars GPU 真机（HPCC SDK 3.10.2.6）；历史验证口径为单卡（`CUDA_VISIBLE_DEVICES=0`）。
- 运行注意：**sox 运行需环境提供真实 `libsox.so`**（`LD_LIBRARY_PATH` 或
  `torchaudio/lib/`）；`LD_LIBRARY_PATH` 含 SDK `ffmpeg/lib`(+thirdparty)、
  `htgpu_llvm/lib`、`lib`、`ompi/lib` + venv 内 `torch/lib`。

### 6. 目录约定

- `code/run_tests.sh`——复现脚本（env 变量口径，无 IP/凭据）；
- `process/method.md`——测试方法简述（算子面、判据、与 torch 模板口径对应）；
- `results/<YYYY-MM-DD>/`、`logs/<YYYY-MM-DD>/`——每轮测试产物（当前为空，仅 `.gitkeep`）。

## 免责声明

本目录内容为 Mars HTHPCC 平台测试记录，按"现状"提供，不作任何明示或默示担保。
问题反馈与联系：labelnet@foxmail.com。
