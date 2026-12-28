# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包配置（onedir，控制台版本）。

构建：pyinstaller packaging\\vocalsep.spec --noconfirm
产物：dist\\VocalSep\\VocalSep.exe
"""

import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

# onnxruntime / llvmlite 的 DLL 不在默认 hook 覆盖范围内，手动带上
binaries = []
for pkg in ("onnxruntime", "llvmlite"):
    try:
        binaries += collect_dynamic_libs(pkg)
    except Exception as exc:  # 包不存在时不影响分离功能
        print(f"[spec] 收集 {pkg} 动态库失败: {exc}", flush=True)

# pyinstaller 注入的 SPECPATH 是**spec 文件本身的路径**；
# 而 spec 里写的脚本相对路径是按 spec 所在目录解析的，所以这里统一换成绝对路径。
_here = Path(globals().get("SPECPATH") or os.getcwd()).resolve()
if _here.is_file():
    _here = _here.parent          # -> <项目>/packaging
ROOT = Path(os.environ.get("VOCALSEP_ROOT") or _here.parent).resolve()
SRC = ROOT / "src"
APP = ROOT / "app.py"
print(f"[spec] ROOT={ROOT}", flush=True)
print(f"[spec] APP={APP} exists={APP.exists()}", flush=True)

datas = []
# demucs 自带 remote/files.txt（legacy 模型清单），必须带进包
datas += collect_data_files("demucs")
# speechbrain 的 yaml/模板（推理时会读）
datas += collect_data_files("speechbrain")
# funasr_onnx 自带的配置片段
datas += collect_data_files("funasr_onnx")
datas += collect_data_files("librosa")
datas += collect_data_files("sklearn")

# 识别/说话人/情绪模型：放 dist\VocalSep\models（speech.models_root 认这个位置）
_models = ROOT / ".models"
for sub in ("paraformer", "ecapa", "sensevoice"):
    p = _models / sub
    if p.is_dir():
        datas.append((str(p), f"models/{sub}"))
        print(f"[spec] 打包模型 {p}", flush=True)

# ⚠ PyInstaller 会把冲突的 msvcp140 改名成 msvcp140-<hash>.dll 丢进某个 *.libs 目录，
# 而 soxr_ext.pyd 的导入表里写死了改名后的名字，加载器只在自己目录/根目录找 →
# 报 "ImportError: DLL load failed while importing soxr_ext"。这里把它复制到 soxr\ 下。
import sysconfig

_sp = Path(sysconfig.get_paths()["purelib"])
for _dll in _sp.glob("numpy.libs/msvcp140-*.dll"):
    datas.append((str(_dll), "soxr"))
    print(f"[spec] 补 soxr 依赖 {_dll.name}", flush=True)

# ⚠ speechbrain / funasr_onnx 的 __init__.py 会 os.listdir(包目录) 搞「懒导出」
# （lazy_export_all → find_imports），而 PyInstaller 只把 .py 塞进 PYZ、磁盘上没有目录，
# 冻结后直接 FileNotFoundError。把这两个包的 .py 源码也当数据带上，目录内容就对得上了。
for _pkg in ("speechbrain", "funasr_onnx"):
    _root = _sp / _pkg
    if not _root.is_dir():
        continue
    _n = 0
    for _py in _root.rglob("*.py"):
        _rel = _py.parent.relative_to(_root).as_posix()
        _dest = _pkg if _rel == "." else f"{_pkg}/{_rel}"
        datas.append((str(_py), _dest))
        _n += 1
    print(f"[spec] {_pkg} 带源码 {_n} 个（懒导出需要）", flush=True)

# 把已下载的 htdemucs 权重打进包，做到开箱离线可用
checkpoints = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
weights = ["955717e8-8726e21a.th"]
for w in weights:
    p = checkpoints / w
    if p.exists():
        datas.append((str(p), "torch_home/hub/checkpoints"))

hiddenimports = [
    "vocalsep",
    "vocalsep.cli",
    "vocalsep.gui",
    "vocalsep.separator",
    "vocalsep.vad",
    "vocalsep.audio_io",
    # demucs 权重里 pickle 引用的是旧路径 numpy.core.multiarray，
    # numpy 2.x 已经把它挪到 numpy._core，两个都得带上，否则 torch.load 报
    # ModuleNotFoundError: No module named 'numpy.core.multiarray'
    "numpy.core",
    "numpy.core.multiarray",
    "numpy.core.numeric",
    "numpy.core._multiarray_umath",
    "numpy._core",
    "numpy._core.multiarray",
    "numpy._core.numeric",
    "demucs",
    "demucs.pretrained",
    "demucs.apply",
    "demucs.hdemucs",
    "demucs.htdemucs",
    "demucs.wiener",
    "demucs.states",
    "demucs.spec",
    "demucs.transformer",
    "demucs.hf",
    "demucs.repo",
    "demucs.demucs",
    "demucs.utils",
    "demucs.audio",
    "julius",
    "einops",
    "lameenc",
    "sphn",
    "soundfile",
    "soxr",
    "miniaudio",
    "yaml",
    "safetensors",
    "huggingface_hub",
    "torchaudio",
    # 逐句切分 / 转文字 / 说话人分组 / 情绪分类
    "vocalsep.speech",
    "vocalsep.emotion",
    "funasr_onnx",
    "funasr_onnx.paraformer_bin",
    "funasr_onnx.sensevoice_bin",
    "funasr_onnx.utils",
    "funasr_onnx.utils.frontend",
    "onnxruntime",
    "onnxruntime.capi",
    "onnxruntime.capi._pybind_state",
    "onnxruntime.capi.onnxruntime_pybind11_state",
    "speechbrain",
    "speechbrain.inference",
    "speechbrain.inference.speaker",
    "speechbrain.inference.interfaces",
    "speechbrain.utils.fetching",
    "speechbrain.utils.parameter_transfer",
    "speechbrain.lobes.models.ECAPA_TDNN",
    "speechbrain.processing.features",
    "sklearn",
    "sklearn.cluster",
    "sklearn.metrics",
    "scipy",
    "scipy.special",
    "joblib",
    "librosa",
    "librosa.effects",
    "numba",
    "llvmlite",
    "hyperpyyaml",
    "ruamel.yaml",
    "yaml",
    "tokenizers",
    "tqdm",
]

# 注意：不要 exclude 任何 torch.* 子模块。torch/__init__.py 末尾会 import torch.distributed，
# 排掉它直接 ModuleNotFoundError（踩过一次）。这些纯 python 子包体积也不大。
excludes = [
    "matplotlib",
    "IPython",
    "notebook",
    "pytest",
    "PyQt5",
    "PySide6",
    "musdb",
    "museval",
    "submitit",
    "dora",
    "hydra",
    "omegaconf",
]

a = Analysis(
    [str(APP)],
    pathex=[str(SRC)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="VocalSep",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,  # 保留控制台：带参数时可直接命令行用；GUI 启动后会隐藏
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="VocalSep",
)
