# VocalSep 工作区规则

> 本文件仅在 VocalSep 工作区（cwd 位于 `D:\lijietao\Documents\VocalSep` 之下）加载。

## 领域

- 项目：**人声分离 / 人声识别 / 逐句切分工具**（把一首歌拆成 `vocals` 人声轨 + `accompaniment` 伴奏轨，给出「有没有人声、什么时候有人声」的时间轴报告；再把 vocals 逐句切成 wav，文件名用识别出的文字，并按说话人分到 `speaker_N/` 子目录）。
- 与 AXERA 工作区（ISP 调参）**无任何关系**：不要读写 `D:\lijietao\Documents\AXERA`，也不要往里写记忆。

## 工作区专属记忆

- 文件：`D:\lijietao\Documents\VocalSep\.dsh\memory.md`
- **每次新会话先读**；用户提到「之前 / 上次 / 记忆 / 继续」时也先读它。
- 写入只写这里，不写全局 `C:\Users\lijietao\.dsh\memory\memory.md`。
- 里面记着本机必须遵守的环境结论（torch 锁定 2.7.1、离线装 wheel 的办法、HF 限流），**动依赖前先看**。

## 技术栈（已定，勿随意更换）

| 项 | 选型 | 说明 |
| --- | --- | --- |
| 语言 | Python 3.12 | uv 托管的 `cpython-3.12.13` |
| 包管理 | uv 建 venv + pip 装 editable 包 | `uv sync`/`uv run` 会重装大 wheel，本机不可靠 |
| 分离模型 | demucs `htdemucs`（PyTorch 2.7.1 CPU） | 4 stem：drums/bass/other/vocals |
| 音频 IO | soundfile + miniaudio + soxr | 不依赖 ffmpeg |
| CLI | argparse（标准库） | 不加 click/typer |
| 测试 | pytest | `python -m pytest -q` |

## 常用命令

```powershell
cd D:\lijietao\Documents\VocalSep
.\.venv\Scripts\vocalsep.exe separate "<歌曲或目录>"   # 分离 + 报告
.\.venv\Scripts\vocalsep.exe detect "<歌曲>" --json x.json   # 只判人声
.\.venv\Scripts\vocalsep.exe split "<歌曲>" -o output  # 逐句切分 + 文字命名 + 说话人分文件夹
.\.venv\Scripts\vocalsep.exe split vocals.wav --no-separate --speakers 2   # 输入已是人声 / 写死人数
.\.venv\Scripts\vocalsep.exe info                      # 环境/权重状态
.\.venv\Scripts\python.exe -m pytest -q                # 单元测试（29 个）
.\.venv\Scripts\python.exe scripts\selfcheck.py        # 端到端自检
```

## 逐句切分的技术选型（2026-12-15 定）

| 环节 | 选型 | 原因 |
| --- | --- | --- |
| 切句 | 自写能量 VAD（`speech.split_sentences`） | 不依赖模型，停顿阈值可调，跟已有 `vad.py` 分工明确 |
| 转文字 | funasr-onnx + Paraformer（中文） | 中文准确率优于 whisper small，CPU 0.1–0.2s/句；模型从 modelscope 下（4.5MB/s） |
| 备选 ASR | faster-whisper | 多语种；但 hf-mirror 只有 0.2MB/s，模型下载慢 |
| 说话人 | speechbrain ECAPA + 余弦层次聚类 | 89MB，纯 CPU；人数用轮廓系数自动挑 |
| 模型目录 | `models_root()`：exe 同级 `models/` → `_internal/models` → 仓库 `.models/` | 打包与开发共用一套查找逻辑 |

## 回答与代码风格

- 中文回答；先给结论，再表格/列表。
- 不得静默吞异常：解码/推理失败要么抛出带路径的错误，要么显式降级并日志说明。
- 改完必须给出验证命令与结果，不写「应该可以」。
