# torchvision 算子真卡测试结果（2026-12-19）

**环境**：Mars GPU 真机（双卡，CUDA_VISIBLE_DEVICES=0），HPCC 3.10.2.6，torch 2.13.0+mars3.10.2.6（fa-venv，torchvision 0.25.0+mars3.10.2.6torch2.13）
**入口**：`python test_torchvision_mars.py`（fa-build）
**日志**：`../logs/2026-12-19/torchvision-2026-12-19.log`

## 结果与覆盖率

| 测试面 | 结果 | 覆盖率 |
|---|---|---|
| 三扩展（_C / image / video_reader）+ 模型前向 | 7/9 PASS | 78% |

## 支持清单（本轮实测通过）

- `_C` 扩展：nms / roi_align / ps_roi / deform_conv 按测试面通过。
- `image` 扩展：libjpeg/png/webp CPU 路径通过。
- `resnet18` GPU 前向：shape=(2,1000) 通过。
- nvjpeg（hcjpeg）GPU 编解码：按判过口径（mean≤3 且 p99≤16，不用 max）通过。

## 不支持 / 已知限制（本轮 2 项 FAIL + 来源 AGENTS.md）

1. **`io.decode_jpeg` FAIL**：`'image' object has no attribute 'decode_jpeg'`——该符号未构建/未导出（构建开关或符号导出问题，待查）。
2. **`VideoReader` decode FAIL**：`ffmpeg gen failed: libxcb-shm.so.0 cannot open shared object file`——系统缺 X11 库（ffmpeg 二进制依赖 3 个 X11 库，环境缺失，非算子缺口）。
3. GPU 视频解码不在栈范围（AGENTS.md）。
4. `read_video` 弃用 / VideoReader 需 pyav（AGENTS.md）。

## 备注

- 零源码改动、纯构建环境变量适配（TORCHVISION_USE_NVJPEG/FFMPEG 开关，SDK hcjpeg/hcimage/hcr 头文件链）。
- FAIL 项 1 为符号导出问题（建议后续核查 image 扩展 decode_jpeg 导出）；FAIL 项 2 为环境库缺失（装 libxcb-shm 可解）。
- 复现：`../code/run_tests.sh`。