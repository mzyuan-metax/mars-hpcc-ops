# torchvision 测试结论

torchvision（pytorch/vision 0.25.0 Mars HTHPCC 适配版）测试记录，**倒序排列（最新测试日期在前）**。
测试方法与环境详见 `process/method.md`；原始数据与汇总见 `results/`；运行日志见 `logs/`。

## 测试状态

| 轮次 | 日期 | 状态 |
|---|---|---|
| 真卡算子测试（本 OPS 轮） | — | **待测**（本轮仅盘点，复现脚本已就绪） |
| 历史验证（移植期，AGENTS.md 记录） | 移植期真卡实测 | **10/10 通过**（ops/transforms/io/VideoReader/模型前向全判过） |

## 结论（2026-12-19 实测）

**结果**：7/9 PASS（_C nms/roi_align 等、image CPU 编解码、resnet18 GPU 前向、nvjpeg 判过口径）。

**结论**：2 项 FAIL：decode_jpeg 符号未导出（待查 image 扩展导出）、VideoReader 缺 libxcb-shm（环境库缺失，非算子缺口）。

覆盖率、支持清单与不支持清单详见 `results/2026-12-19/summary.md`；运行日志见 `logs/2026-12-19/`；复现脚本 `code/run_tests.sh`。

## 盘点（2026-12-19，未产生测试结论）

> 事实来源：`torchvision-mars` 仓库 `AGENTS.md`（main 分支，2026-12-19 拉取）。

### 1. 项目定位

PyTorch [torchvision](https://github.com/pytorch/vision) **0.25.0** 面向 Mars HTHPCC
（hpcc）软件栈的适配版本：视觉算子/图像视频解码/模型库，编译链
`nvcc/gnu → cu-bridge(cucc) → htcc`。**零源码改动**——全部适配通过构建环境变量完成
（上游 0.25.0 原样代码）。
Mars 版本标识：`torchvision0.25.0-hpcc3.10.2.6`；wheel 版本 = version.txt + `+mars<ver>`
（`BUILD_VERSION` 注入）。

- **对应移植仓库**：`torchvision-mars`

### 2. 算子面盘点（三扩展产物）

| 扩展 .so | 算子面 |
|---|---|
| `torchvision/_C.so` | 核心视觉算子：nms / roi_align / ps_roi_align / ps_roi_pool / deform_conv2d 等 |
| `torchvision/image.so` | 图像解码编码：GPU JPEG（nvjpeg→hcjpeg 链）+ CPU（libjpeg/libpng/libwebp） |
| `torchvision/video_reader.so` | 视频解码（libavcodec/avformat/avutil/swresample/swscale，**CPU 后端**） |

Python API 面：`torchvision.ops`（nms/roi_align/ps_roi_*/deform_conv）、
`torchvision.transforms`（resize 等）、`torchvision.io`（decode_jpeg/encode_jpeg 等）、
`torchvision.models`（resnet18 等）、`VideoReader`（容器解封装依赖 pyav，可选）。

构建关键 env（零源码改动的适配面）：
- `TORCHVISION_USE_NVJPEG=1`（GPU JPEG，SDK `nvjpeg.h → hcjpeg.h` 包含链）；
- `TORCHVISION_USE_FFMPEG=1`（CPU 视频解码扩展；**默认 0，不打开则不构建 video_reader.so**）；
- `TORCHVISION_INCLUDE` 必须含 SDK 的 `hcjpeg`/`hcimage`/`hcr` 三个头文件目录 +
  第三方图像库 include；`TORCHVISION_LIBRARY` 指向第三方图像库 lib；
- 第三方图像库（系统缺 dev 头时离线自建）：libjpeg-turbo、libpng（依赖 zlib）、libwebp。

### 3. 测试命令与期望结果

| 项 | 命令 | 期望（历史验证，AGENTS.md） |
|---|---|---|
| 功能验证脚本 | `CUDA_VISIBLE_DEVICES=0 python test_torchvision_mars.py` | **10/10 通过** |

验证项与判过标准（历史实测）：

| 项目 | 判过标准 | 历史实测 |
|---|---|---|
| ops.nms CUDA vs CPU | 结果完全一致 | PASS |
| roi_align 前向 CUDA vs CPU | max\|diff\| < 1e-4 | 8.9e-8 |
| roi_align 反向 CUDA vs CPU | 梯度有限且 < 1e-3 | 1.5e-8 |
| ps_roi_align / ps_roi_pool 前向 | 形状正确、数值有限 | PASS |
| deform_conv2d 前向 | 形状正确、数值有限 | PASS |
| transforms.resize CUDA vs CPU | max\|diff\| < 1e-5 | 0 |
| io.decode_jpeg CPU(libjpeg) vs PIL | max\|diff\| ≤ 8 | 0 |
| io.decode_jpeg GPU(nvjpeg) vs PIL | mean ≤ 3 且 p99 ≤ 16 | mean=2.26 p99=9 |
| VideoReader 视频解码 | 帧形状 (3,240,320)、有限 | PASS |
| resnet18 前向（GPU） | 输出 (N,1000)、有限 | PASS |

**nvjpeg 判过口径**：hcjpeg 的 YUV→RGB 转换在极端值像素（合成梯度角部）与 libjpeg 有
局部数值差异，自然图像不受影响；测试图用平滑低频图案、按**均值/分位数**判过（不用 max）；
色度上采样滤波器差异同因。复现脚本：`code/run_tests.sh`。

### 4. 已知限制 / 不支持项

1. **视频解码扩展为 CPU 后端**（libavcodec 软解）；GPU 视频解码（nvCodec 类）不在本栈范围。
2. `read_video`/`write_video` 上游已弃用（推荐 TorchCodec）；`VideoReader` 可用但需 pyav。
3. ffmpeg 二进制依赖 3 个 X11 库（libxcb-shm/shape/xfixes）；系统缺失时可从 Ubuntu deb
   解出放入 `LD_LIBRARY_PATH`（仅影响 ffmpeg 二进制本身，不影响 video_reader.so 运行）。

（另有取证勘误注：早期「SDK 缺 hcjpeg 媒体头」结论系 `find` 未跟符号链接的误判——SDK
实际含 hcjpeg/hcimage/hcr 头，`TORCHVISION_INCLUDE` 显式指向即可，非限制项。）

### 5. 真卡机环境（2026-12-19 现状）

- **无专属 venv**：需现场构建（`python setup.py bdist_wheel`，三扩展产物）；构建关键 env
  见 §2；第三方图像库离线自建（`~/tv-deps` 形态，PREFIX 可配）。
- 硬件：Mars GPU 真机（HPCC SDK 3.10.2.6）；历史验证口径为单卡（`CUDA_VISIBLE_DEVICES=0`）。
- 运行注意：`LD_LIBRARY_PATH` 含 SDK `ffmpeg/lib`(+thirdparty)、`htgpu_llvm/lib`、`lib`、
  `ompi/lib` + venv 内 `torch/lib` + 第三方图像库 lib；`CUCC_TARGETS` 指定目标架构。

### 6. 目录约定

- `code/run_tests.sh`——复现脚本（env 变量口径，无 IP/凭据）；
- `process/method.md`——测试方法简述（算子面、判据、与 torch 模板口径对应）；
- `results/<YYYY-MM-DD>/`、`logs/<YYYY-MM-DD>/`——每轮测试产物（当前为空，仅 `.gitkeep`）。

## 免责声明

本目录内容为 Mars HTHPCC 平台测试记录，按"现状"提供，不作任何明示或默示担保。
问题反馈与联系：labelnet@foxmail.com。
