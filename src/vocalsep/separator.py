"""demucs 分离封装。

只走 ``demucs.pretrained.get_model`` + ``demucs.apply.apply_model`` 这条底层路径，
不碰 ``demucs.api`` / ``demucs.audio.AudioFile``（它们依赖 ffmpeg 命令行，本机没有 ffmpeg）。
"""

from __future__ import annotations

import os
import traceback
from pathlib import Path

import numpy as np

from .audio_io import resample, to_model_channels

__all__ = [
    "MODEL_SR",
    "DEFAULT_MODEL",
    "SeparateError",
    "StemSeparator",
    "pick_device",
    "cache_dir",
    "cached_models",
]

#: demucs htdemucs 系列的训练采样率
MODEL_SR = 44100
DEFAULT_MODEL = "htdemucs"


class SeparateError(RuntimeError):
    """模型加载/推理失败（含权重下载失败）。"""


def pick_device(choice: str) -> str:
    import torch

    if choice == "cpu":
        return "cpu"
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise SeparateError(
                "要求 cuda 但 torch 报告 CUDA 不可用（本机 torch 是 CPU 版，或驱动不匹配）"
            )
        return "cuda"
    if choice != "auto":
        raise ValueError(f"device 只支持 auto/cpu/cuda，收到 {choice!r}")
    return "cuda" if torch.cuda.is_available() else "cpu"


def cache_dir() -> Path:
    torch_home = os.environ.get("TORCH_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache", "torch"
    )
    return Path(torch_home) / "hub" / "checkpoints"


def cached_models() -> set[str]:
    d = cache_dir()
    if not d.is_dir():
        return set()
    return {p.name for p in d.iterdir() if p.is_file() and p.suffix in {".th", ".pt", ".bin"}}


class StemSeparator:
    """加载一次模型、反复分离多个文件（模型加载很贵，别每首歌都重建）。"""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "auto",
        shifts: int = 1,
        overlap: float = 0.25,
        jobs: int = 0,
        progress: bool = False,
    ) -> None:
        from demucs.pretrained import get_model

        if shifts < 1:
            raise ValueError(f"shifts 至少为 1，收到 {shifts}")
        if not 0.0 <= overlap < 1.0:
            raise ValueError(f"overlap 需在 [0,1)，收到 {overlap}")

        self.model_name = model_name
        self.device = pick_device(device)
        self.shifts = shifts
        self.overlap = overlap
        self.jobs = jobs
        self.progress = progress

        try:
            model = get_model(name=model_name)
        except Exception as exc:  # 下载失败/模型名不存在，都归并成可读错误
            # 带上原始堆栈末几帧：打包环境里异常常来自 demucs/torch 内部，只有类型+消息
            # 根本看不出是哪个文件读崩的。
            where = "".join(traceback.format_tb(exc.__traceback__)[-3:]).strip()
            detail = f"{type(exc).__name__}: {exc}"
            if where:
                detail = f"{detail}\n{where}"
            raise SeparateError(f"加载 demucs 模型 {model_name!r} 失败: {detail}") from exc

        model.eval()
        model.to(self.device)
        self.model = model
        self.sources = list(model.sources)
        self.audio_channels = int(model.audio_channels)
        self.samplerate = int(model.samplerate)

    def separate(self, wav: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        """``wav`` 为 ``[channels, samples]`` float32，返回 {stem 名: [channels, samples]}。

        额外提供 ``accompaniment`` = 除 vocals 以外所有 stem 之和（2-stem 模式用）。
        """
        import torch
        from demucs.apply import apply_model

        if wav.size == 0:
            raise SeparateError("输入波形为空")

        orig_channels = int(wav.shape[0])
        if sr != self.samplerate:
            wav = resample(wav, sr, self.samplerate)
            sr = self.samplerate
        wav = to_model_channels(np.asarray(wav, dtype=np.float32), self.audio_channels)

        mix = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
        try:
            with torch.no_grad():
                est = apply_model(
                    self.model,
                    mix[None],
                    device=self.device,
                    shifts=self.shifts,
                    split=True,
                    overlap=self.overlap,
                    progress=self.progress,
                    num_workers=self.jobs,
                )
        except Exception as exc:
            raise SeparateError(f"推理失败: {type(exc).__name__}: {exc}") from exc

        est = est[0].detach().cpu().numpy()  # [sources, channels, samples]
        stems = {name: est[i] for i, name in enumerate(self.sources)}

        if orig_channels == 1:
            stems = {k: v.mean(axis=0, keepdims=True) for k, v in stems.items()}

        if "vocals" in stems:
            acc = sum(v for k, v in stems.items() if k != "vocals")
            stems["accompaniment"] = acc
        return stems
