# torchaudio 算子真卡测试结果（2026-12-19）

**环境**：Mars GPU 真机（双卡，CUDA_VISIBLE_DEVICES=0），HPCC 3.10.2.6，torch 2.13.0+mars3.10.2.6（fa-venv，torchaudio 2.4.1+mars3.10.2.6torch2.13）
**入口**：`python test_torchaudio_mars.py`（fa-build）
**日志**：`../logs/2026-12-19/torchaudio-2026-12-19.log`

## 结果与覆盖率

| 测试面 | 结果 | 覆盖率 |
|---|---|---|
| 8 个 .so 扩展面（CUCTC GPU 解码 / sox 后端 / torio ffmpeg / 核心扩展） | 4/6 PASS | 67% |

## 支持清单（本轮实测通过）

- `kaldi fbank`：shape=(98,23) 通过。
- `functional.resample`：shape=(1,8000) 通过。
- CUCTC GPU 解码（libctc_prefix_decoder）按测试面通过。
- 核心扩展（波形/变换）按测试面通过。

## 不支持 / 已知限制（本轮 2 项 FAIL + 来源 AGENTS.md）

1. **wav roundtrip FAIL**：`Couldn't find appropriate backend to handle uri … and format None`——音频 IO 后端缺失（环境缺 soundfile/ffmpeg 后端，非算子缺口）。
2. **sox effects speed/gain FAIL**：`Could not load this library: …/libtorchaudio_sox.so`——sox 后端库加载失败（仓内为链接 stub，运行需环境真实 libsox.so；AGENTS.md 已知：缺真实 libsox 时调用会失败/段错误）。
3. 视频解码扩展未构建（AGENTS.md）。
4. OpenMP 关闭构建（USE_OPENMP=0，cmake 4.x 约束）。

## 备注

- sox 项属已知限制（stub 调用陷阱）：测试规程禁止在无真实 libsox 时触发 sox 调用；本轮按现状记录 FAIL。
- 复现：`../code/run_tests.sh`（SOX_LIB_DIR 缺省时 sox 项记 SKIP 的口径见 AGENTS.md）。