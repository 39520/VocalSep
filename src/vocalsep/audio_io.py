"""音频读写：soundfile 优先，miniaudio 兜底（mp3/aac 等），soxr 重采样。

刻意不依赖 ffmpeg，也不走 demucs 自带的 ffmpeg 解码路径
（本机没有安装 ffmpeg，见 .dsh/memory.md）。
"""

from __future__ import annotations

import numpy as np
import soundfile as sf
import soxr

__all__ = [
    "AudioLoadError",
    "load_audio",
    "resample",
    "to_model_channels",
    "write_wav",
    "SUBTYPES",
]

#: soundfile 写 wav 时允许的位深/编码
SUBTYPES = {"16": "PCM_16", "24": "PCM_24", "32": "FLOAT"}


class AudioLoadError(RuntimeError):
    """音频既不能用 soundfile 也不能用 miniaudio 解码时抛出。"""


def _read_soundfile(path: str) -> tuple[np.ndarray, int]:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    # soundfile 返回 [samples, channels]，内部统一成 [channels, samples]
    return np.ascontiguousarray(data.T), int(sr)


def _read_miniaudio(path: str) -> tuple[np.ndarray, int]:
    import miniaudio

    info = miniaudio.get_file_info(path)
    decoded = miniaudio.decode_file(
        path,
        output_format=miniaudio.SampleFormat.FLOAT32,
        nchannels=info.nchannels,
        sample_rate=info.sample_rate,
        dither=miniaudio.DitherMode.NONE,
    )
    arr = np.asarray(decoded.samples, dtype=np.float32)
    arr = arr.reshape(-1, info.nchannels).T
    return np.ascontiguousarray(arr), int(decoded.sample_rate)


def load_audio(path: str, *, target_sr: int | None = 44100) -> tuple[np.ndarray, int]:
    """读音频为 ``[channels, samples]`` float32，并（可选）重采样到 ``target_sr``。

    返回 ``(waveform, sample_rate)``，sample_rate 为最终采样率。
    """
    errors: list[str] = []
    wav: np.ndarray | None = None
    sr = 0
    for loader in (_read_soundfile, _read_miniaudio):
        try:
            wav, sr = loader(path)
            break
        except Exception as exc:  # 两个后端都试，失败原因汇总后抛出
            errors.append(f"{loader.__name__}: {type(exc).__name__}: {exc}")
    if wav is None:
        raise AudioLoadError(f"无法解码音频 {path!r}；尝试过: " + " | ".join(errors))

    if wav.size == 0:
        raise AudioLoadError(f"音频为空（0 采样）: {path!r}")

    if target_sr is not None and sr != target_sr:
        wav = resample(wav, sr, target_sr)
        sr = target_sr
    return wav, sr


def resample(wav: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    """对 ``[channels, samples]`` 做高质量重采样。"""
    if sr == target_sr:
        return np.ascontiguousarray(wav, dtype=np.float32)
    out = soxr.resample(wav.T, sr, target_sr, quality="HQ")
    return np.ascontiguousarray(out.T, dtype=np.float32)


def to_model_channels(wav: np.ndarray, n_channels: int) -> np.ndarray:
    """把声道数适配到模型要求（模型是立体声时，单声道复制成双声道）。"""
    ch = wav.shape[0]
    if ch == n_channels:
        return wav
    if ch == 1 and n_channels == 2:
        return np.repeat(wav, 2, axis=0)
    if ch == 2 and n_channels == 1:
        return wav.mean(axis=0, keepdims=True)
    # 其它情况：先混成单声道，再复制到目标声道数
    mono = wav.mean(axis=0, keepdims=True)
    return np.repeat(mono, n_channels, axis=0)


def write_wav(path: str, wav: np.ndarray, sr: int, *, bit_depth: str = "16") -> None:
    """写 wav。``wav`` 为 ``[channels, samples]``。"""
    if bit_depth not in SUBTYPES:
        raise ValueError(f"bit_depth 只支持 {sorted(SUBTYPES)}，收到 {bit_depth!r}")
    sf.write(path, np.ascontiguousarray(wav.T), sr, subtype=SUBTYPES[bit_depth])
