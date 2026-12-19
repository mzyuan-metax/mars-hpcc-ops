# torchvision 测试方法

> 对齐 mars-hpcc-ops 约定（见 `../../README.md`；口径基准：`../../torch/process/op-coverage-method.md`）。
> 本轮为盘点轮，方法在真卡测试执行时生效。

## 1. 测试对象与算子面

- 对象：`torchvision-mars`（上游 pytorch/vision 0.25.0，零源码改动）构建产出的 wheel
  （Mars HTHPCC 栈，cu-bridge 编译链；三扩展 `_C.so`/`image.so`/`video_reader.so`）。
- 算子面：ops（nms/roi_align/ps_roi_align/ps_roi_pool/deform_conv2d）、transforms
  （resize 等）、io（decode_jpeg CPU/GPU）、VideoReader、models（resnet18 前向）。

## 2. 测试命令与判据

| 项 | 命令 | 判过标准（AGENTS.md 历史口径） |
|---|---|---|
| 功能验证 | `CUDA_VISIBLE_DEVICES=0 python test_torchvision_mars.py` | **10/10 通过** |

判读规则（逐项判过标准见 README §3 表）：
- **主口径 = 10/10**；CUDA vs CPU 一致性项（nms 完全一致、roi_align < 1e-4、resize < 1e-5）
  掉档即回归；
- **nvjpeg 判过口径特殊**：按 mean ≤ 3 且 p99 ≤ 16 判过（**不用 max**）——hcjpeg 的
  YUV→RGB 与色度上采样在极端值/高频色度像素上有预期局部差异，测试图用平滑低频图案；
- VideoReader 项需 pyav（容器解封装）；缺失记 SKIP 不记 FAIL（可选依赖）；
- resnet18 前向为模型级 smoke（输出 (N,1000)、有限），覆盖 _C 扩展在真实模型图的链路。

## 3. 与 torch 模板口径的对应

| torch 模板状态 | 本项目映射 |
|---|---|
| pass | 验证项达判过标准 |
| unsupported（预期行为） | GPU 视频解码（nvCodec 类，不在本栈范围）；read_video/write_video（上游弃用） |
| error（非缺口定性） | 无预期项；出现即逐条列 `results/` 复核 |
| skip | VideoReader 缺 pyav 时的 SKIP（可选依赖） |
| poison | 无已知项；出现即隔离记录 |

## 4. 环境

- Mars GPU 真机，HPCC SDK 3.10.2.6；单卡（`CUDA_VISIBLE_DEVICES=0`）。
- Python 环境：**无专属 venv**——测试前需构建 wheel 并安装到目标环境；构建关键 env：
  `TORCHVISION_USE_NVJPEG=1`、`TORCHVISION_USE_FFMPEG=1`、`TORCHVISION_INCLUDE`
  （SDK hcjpeg/hcimage/hcr + 第三方图像库头）、`TORCHVISION_LIBRARY`、`CUCC_TARGETS`。
- 第三方图像库（libjpeg-turbo/libpng/libwebp/zlib）系统缺失时离线自建（`TV_DEPS` 前缀，
  默认 `~/tv-deps`）。
- 运行注意：`LD_LIBRARY_PATH` 含第三方图像库 lib、SDK `ffmpeg/lib`(+thirdparty)、
  `htgpu_llvm/lib`、`lib`、`ompi/lib` + venv 内 `torch/lib`（脚本自动拼装）。
- 验证脚本来源：`torchvision-mars` 源码仓根 `test_torchvision_mars.py`（`REPO_DIR` 指定）。

## 5. 产物落盘

- `results/<日期>/torchvision.jsonl`（整轮一行 + 判过项明细 grep 提取）；
- `logs/<日期>/test_torchvision_mars-*.log`（完整运行日志）；
- 10 项逐条 PASS/FAIL 与实测差值从日志提取入汇总，README 顶部倒序补结论。
