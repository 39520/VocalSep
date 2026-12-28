# VocalSep — 人声分离 · 逐句切分 · 说话人分组 · 情绪分类

把一首歌 / 一段视频拆成 **人声（vocals）** 和 **伴奏（accompaniment）**，给出一份「有没有人声、几分几秒有人声」的报告；再把**人声一句一句切下来，用识别出的文字当文件名，按说话人分到不同文件夹，并可再按情绪（生气 / 沮丧 / 平静 …）分一层**。

- 分离模型：demucs **htdemucs**（Meta 开源，4 stem：drums / bass / other / vocals），CPU 推理，无需显卡。
- 解码：soundfile + miniaudio（**不需要 ffmpeg**，mp3 直接用），重采样用 soxr。
- 人声识别：在分离出的 vocals 轨上做「电平 + 谐波性 + 语音频带」三路打分 + 迟滞判决，输出人声时间轴。
- 逐句切分：能量 VAD（25ms 帧 / 10ms 帧移，相对阈值 + 迟滞），停顿 >0.32s 断开、短缝合并、超长句按最安静处拆。
- 转文字：**Paraformer 中文 ONNX**（modelscope，227MB，CPU 上 3 秒语音约 0.1–0.2s），可切 faster-whisper 走多语种（日语/英语用 `--asr whisper --language ja`）。
- 说话人分组：**speechbrain ECAPA-TDNN** 提 192 维声纹 → 余弦距离层次聚类，人数用轮廓系数自动挑（挑不出明显结构就当一个人）。
- 情绪分类（可选，`--emotion`）：**SenseVoiceSmall ONNX**（230MB，量化版，CPU 每句约 0.2–0.3s）读每句语气 → 生气 / 沮丧 / 平静 / 开心 / 害怕 / 厌恶 / 惊讶 / 其他。这是「声音语气」估计（训练素材是说话），没有置信度；唱歌/混响多的人声准确率明显下降，短句仅作参考。

## 下载即用（Windows x64，免安装）

**[⬇ VocalSep-0.3.0-win64-portable.zip（892 MB）](https://github.com/39520/VocalSep/releases/download/v0.3.0-portable/VocalSep-0.3.0-win64-portable.zip)**

1. 下载 zip，解压到任意目录（例如 `D:\VocalSep`，**别放** `C:\Program Files`）
2. 双击 `VocalSep.exe`
3. 若被 SmartScreen 拦：**更多信息 → 仍要运行**；杀软报未知程序选 **允许**

不需要安装 Python、不需要联网、不需要管理员权限，模型全部随包。
解压后约 1.49 GB；SHA256 `18594DFF28DFB3C5D9D0CD3FDA0761B60616545BF9F7840C9791FE3FDCD4DF46`。

## 现状（2026-12-28）

| 能力 | 状态 | 证据 |
| --- | --- | --- |
| 单元测试 | ✅ 34 passed | `.venv\Scripts\python.exe -m pytest -q` |
| 端到端自检（合成音频 → 分离 → 校验） | ✅ 通过 | `scripts\selfcheck.py`：重构误差 rms 2.31%，VAD 命中 0–6.02s |
| mp3 输入（无 ffmpeg） | ✅ | 10.0s mp3 → `vocals.wav` + `accompaniment.wav` |
| 2 轨 / 4 轨输出 | ✅ | `--stems 2` / `--stems 4` |
| 人声报告 md + json | ✅ | `output\demo_song\report.md` |
| 逐句切分 + 文字命名 + 说话人分文件夹 | ✅ | 两说话人 6 句测试音频：切 6 句、识别 6 句、聚类 A/B 全对（轮廓系数 0.75） |
| 情绪分类（`--emotion`） | ✅ | 同上 6 句：`speaker_1\平静\0001_…wav`、`speaker_2\平静\…`；2 人 / 6 句全判平静（合成语音，符合预期） |
| CPU 速度 | ≈0.83x 实时 | i7-12700H，10s 音频耗时 12s（分句另计）；情绪每句 +0.2–0.3s |

## 快速开始

```powershell
cd C:\VocalSep

# 1) 看环境（torch 版本、权重缓存）
.\venv\Scripts\vocalsep.exe info

# 2) 分离一首歌：输出 output\<歌名>\vocals.wav + accompaniment.wav + report.md/json
.\venv\Scripts\vocalsep.exe separate "D:\music\song.mp3"

# 3) 只要「有没有人声」的结论（不写 wav）
.\venv\Scripts\vocalsep.exe detect "D:\music\*.mp3" --json detect.json

# 4) 没有素材时先造一个 10s 演示音频
.\venv\Scripts\python.exe scripts\make_sample.py --out output\demo
.\venv\Scripts\vocalsep.exe separate output\demo\demo_song.mp3
```

首次运行会自动下载 `htdemucs` 权重（约 80MB）到 `%USERPROFILE%\.cache\torch\hub\checkpoints`，之后离线可用。
（HF 被限流时设 `HF_HUB_OFFLINE=1` 强制走 demucs 的 AWS 源；权重已缓存时不受影响。）

## 输出结构

```
output/
  song/
    vocals.wav          # 人声
    accompaniment.wav   # 伴奏 = 其它 stem 之和
    report.md           # 人声报告：判断/时长/占比/时间轴
    report.json         # 同一份内容的机器可读版
```

`--stems 4` 时改为 `drums.wav / bass.wav / other.wav / vocals.wav`。

## 逐句切分 + 说话人分组

```powershell
# 直接给整首歌：先分离，再逐句切、识别、按说话人分组
.\venv\Scripts\vocalsep.exe split "D:\music\song.mp3" -o output

# 输入已经是纯人声：跳过分离，快很多
.\venv\Scripts\vocalsep.exe split vocals.wav --no-separate

# 固定人数（知道是几个人时比自动判断稳）
.\venv\Scripts\vocalsep.exe split talk.mp3 --speakers 2

# 再按情绪分子目录（speaker_N/情绪/文件名）
.\venv\Scripts\vocalsep.exe split vocals.wav --no-separate --emotion
```

输出结构：

```
output/song/
  vocals.wav                 # --save-vocals 时才有
  sentences/
    speaker_1/
      0001_大家好今天我们来聊聊人声分离.wav
      0003_它可以把人声和伴奏分开.wav
    speaker_2/
      0002_我觉得这个功能挺实用的.wav
    segments.json            # 每句的起止时间、说话人、情绪、文字、文件名
    segments.md              # 同一份内容的表格
```

加了 `--emotion` 后多一层情绪目录（没开的还是上面的原布局）：

```
output/song/sentences/speaker_1/
  平静/  0001_大家好今天我们来聊聊人声分离.wav
  生气/  0003_它可以把人声和伴奏分开.wav
```

| 参数 | 含义 | 默认 |
| --- | --- | --- |
| `--no-separate` | 输入已是人声，跳过 demucs | 关 |
| `--save-vocals` | 顺手保存分离出的 `vocals.wav` | 关 |
| `--asr` | `auto` / `paraformer`（中文快）/ `whisper` | `auto` |
| `--speakers` | `auto` 或写死人数 `1`/`2`/`3`/`4` | `auto` |
| `--gap` | 停顿超过多少秒算下一句 | `0.32` |
| `--min-len` / `--max-len` | 最短 / 最长句长（秒） | `0.6` / `12` |
| `--clip-sr` | 切出来的 wav 采样率：`16000` 省空间、`orig` 保真 | `16000` |
| `--no-text` / `--no-speakers` | 关掉识别 / 关掉说话人分组 | 关 |
| `--emotion` | 再按情绪分一层子目录（生气/沮丧/平静/开心/害怕/厌恶/惊讶/其他） | 关 |

几点要知道的：

- **文件名就是识别结果**，识别错字（同音字）会直接体现在文件名上；歌曲里有伴奏残留、混响重时错字更多。要更准就换 `--asr whisper --whisper medium`（慢 3–5 倍，模型另下）。
- **说话人分组靠声纹**，同一个人在不同音高/情绪下可能被拆成两个，两个人音色接近时可能并成一个。知道人数时用 `--speakers 2` 比自动判断稳。人数判断只看轮廓系数，宁可少分不多分。
- 短于 `--min-len` 的碎片（嗯、啊、气口）会被丢掉；想保留就调小。
- 首次使用会下模型：Paraformer 227MB（modelscope，国内快）、ECAPA 89MB（hf-mirror）、情绪 SenseVoice 230MB（modelscope，`--emotion` 时才用），放到 `models/`，之后离线可用。
- 情绪标签来自声音语气，**没有置信度**；唱歌/混响多/多人和声会明显退化，短句（<1 秒）仅作参考。

## 参数

| 参数 | 含义 | 默认 |
| --- | --- | --- |
| `--model` | `htdemucs`（快）/ `htdemucs_ft`（4 倍慢、质量略好） | `htdemucs` |
| `--device` | `auto` / `cpu` / `cuda` | `auto`（当前 torch 是 CPU 版 → cpu） |
| `--stems` | `2`=人声+伴奏，`4`=四轨 | `2` |
| `--shifts` | 随机移位增强次数，越大越稳越慢 | `1` |
| `--overlap` | 分段重叠比例 | `0.25` |
| `--bit-depth` | wav 位深 `16`/`24`/`32` | `16` |
| `-o/--out` | 输出根目录 | `./output` |
| `--no-stems` | 只出报告不写 wav | 关 |
| `--no-report` | 只写 wav 不出报告 | 关 |
| `-r/--recursive` | 目录输入时递归 | 关 |

同名目录已存在时不覆盖，自动加 `_2`、`_3` 后缀。

## 人声报告怎么判的

- 分析帧 23ms、帧移 10ms。三路分数：
  - **电平**：相对本曲峰值 −30dB 归一（整首都在唱时也能接近 1）；
  - **谐波性**：频谱平坦度越低越像人声（噪声/打击平坦度高）；
  - **语音频带**：300–3400Hz 能量占比。
- 迟滞判决：分数 ≥0.50 开、<0.30 关；短于 0.15s 的段丢弃，短于 0.20s 的静音缝合并。
- 「有人声」= 人声总时长 ≥1s 且占比 ≥2%。
- 阈值都在 `src/vocalsep/vad.py` 的 `VadConfig` 里，可按素材调。

## 目录

```
src/vocalsep/
  audio_io.py    # 解码 / 重采样 / 声道适配 / 写 wav
  separator.py   # demucs 加载与推理（不依赖 ffmpeg）
  vad.py         # 人声活动检测 + 报告
  speech.py      # 逐句切分 + 转文字 + 说话人向量聚类 + 落盘
  emotion.py     # 情绪识别（SenseVoice ONNX），按 speaker_N/情绪/ 落盘
  gui.py         # 深色科技风图形界面（纯 tkinter 自绘）
  cli.py         # 命令行
tests/           # 34 个单元测试，不需要模型和网络
scripts/
  selfcheck.py       # 端到端自检（合成音频 → 分离 → 校验）
  make_sample.py     # 生成演示 wav/mp3
  make_speech.ps1    # 用系统 TTS 造两人对话测试音频（造验证素材用）
  assemble_speech.py # 把单句 TTS 拼成一条对话，并按需变调造第二个人
```

## 开发

```powershell
.\.venv\Scripts\python.exe -m pytest -q            # 单元测试
.\.venv\Scripts\python.exe scripts\selfcheck.py    # 端到端自检（要权重）
.\.venv\Scripts\python.exe -m vocalsep --help      # 与 vocalsep.exe 等价
```

改完代码不用重装：项目以 editable 方式装在 `.venv` 里（`import vocalsep` 直接指向 `src/`）。

## 独立 exe（双击即用，不需要 Python）

免安装包：**`VocalSep-0.3.0-win64-portable.zip`（892 MB）**，解压后双击 `VocalSep.exe` 即可，整个文件夹 1.49 GB（torch + demucs 权重 + Paraformer 227MB + ECAPA 89MB + SenseVoice 230MB，全部随包，离线可用）。

| 用法 | 操作 |
| --- | --- |
| 图形界面 | 双击 `VocalSep.exe`：选文件/文件夹 → 选输出目录 → 勾「分句提取」→ 想按情绪分目录再勾「情绪分类」→「开始处理」，右侧日志实时显示每句的识别结果，完成后「打开」输出目录 |
| 命令行 | `VocalSep.exe separate "歌.mp3"`、`VocalSep.exe split "歌.mp3"`、`VocalSep.exe detect "歌.mp3" --json r.json`、`VocalSep.exe info` |
| 诊断 | `VocalSep.exe --debug-read <文件>`：核对打包环境里这个文件能不能被正常读出来 |

⚠️ **别放在「文档加密」目录**：一些企业电脑装了文档加密软件（DLP），未签名程序从受保护目录读取时拿到的是密文（表现为「模型加载失败」「文件大小对不上」，实测某文件磁盘 682 字节、程序读到 4778 字节）。换个普通目录（如 `C:\VocalSep`、`D:\Tools\VocalSep`）即可；必要时把 `VocalSep.exe` 加进加密软件白名单。

重新打包（本机实测约 6 分钟；PyInstaller 分析 torch + sklearn + librosa 较重）：

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build_exe.ps1
# 产物 dist\VocalSep\，把整个文件夹拷到 C 盘再运行
```

打包时踩到并已兜住的坑（改打包配置时别删掉这些 guard / 步骤）：

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `import torch` 崩在 `SyntaxError: invalid or missing encoding declaration` | torch 导入时调 `traceback.format_stack()`，PyInstaller 的 loader 对空/二进制文件解码抛错，`linecache` 不捕获 | `_guard_linecache()` |
| `OSError: could not get source code` | torch 的 `_config_module` 用 `inspect.getsource` 解析 `@compile_ignored`，冻结模块源码不可得 | `_guard_inspect()` |
| `ModuleNotFoundError: No module named 'torch.distributed'` | spec 里 exclude 了 torch 子模块，而 `torch/__init__.py` 会 import 它 | 不 exclude 任何 `torch.*` |
| `UnicodeDecodeError: 'gbk' codec ...` | demucs 读自带 yaml / `files.txt` 没写 encoding，中文 Windows 默认 GBK | `_guard_open()`（含 `pathlib`） |
| `UnicodeDecodeError` 在 `importlib.metadata.entry_points` | torch 2.7 末尾扫描 dist-info 元数据，个别文件非 UTF-8 | `_guard_metadata()` |
| `ModuleNotFoundError: No module named 'numpy.core.multiarray'` | 权重 pickle 引用旧 numpy 路径，numpy 2.x 挪到 `numpy._core` | spec 里同时 hiddenimport `numpy.core.*` 与 `numpy._core.*` |
| `ImportError: DLL load failed while importing soxr_ext` | PyInstaller 把冲突的 `msvcp140.dll` 改名为 `msvcp140-<hash>.dll` 丢进别的 `*.libs` 目录，而 `soxr_ext.pyd` 的导入表写死那个名字，加载器只在自己目录/根目录找 | spec 里把它复制到 `soxr\`；`build_exe.ps1` 把 `_internal` 下找到的**所有** `msvcp140-<hash>.dll` 都补进 `soxr\` 和根目录（只补「第一个」会因哈希不同而失败） |
| `FileNotFoundError: ...\_internal\speechbrain\utils` 或 `module 'speechbrain.utils' has no attribute 'quirks'` | speechbrain / funasr_onnx 的 `__init__.py` 用 `os.listdir(包目录)` 做懒导出，冻结后磁盘上没有这些目录 | spec 把这两个包的 `.py` 源码也当数据带上 |
| 模型加载失败（exe 里 `models_root()` 找不到） | onedir 的 datas 落在 `_internal\` 下 | `speech.models_root()` 依次找 `exe同级\models`、`_MEIPASS\models`、`_internal\models` |

## 环境注意（踩过的坑）

1. **torch 锁 2.7.1**：`torch 2.12.0+cpu` 在本机 Win10 22H2 上 `import torch` 直接 `WinError 1114`（c10.dll 初始化失败），`2.7.1+cpu` 实测正常。升级前先 `python -c "import torch"` 验证。
2. **不要用 `uv sync` / `uv run` 重装依赖**：大 wheel 从 Nexus 常超时。离线装法见 `.dsh/memory.md`。
3. `uv pip install -e .` 在本机会报 `build_wheel.txt: stream did not contain valid UTF-8`（uv 的 PEP517 钩子读取问题），改用 `python -m pip install --no-deps --no-build-isolation -e .`。
