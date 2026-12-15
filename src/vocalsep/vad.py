"""人声活动检测（VAD）：在已分离出的 vocals 轨上判断「什么时候有人声」。

不上深度学习 VAD：demucs 的 vocals 轨本身已经把伴奏压得很低，
用「能量 + 频谱平坦度（谐波性）+ 语音频带占比」三路打分 + 迟滞判决就够用，
而且零额外模型、零下载。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "VadConfig",
    "VocalSegment",
    "VocalActivity",
    "detect_vocal_activity",
    "format_timeline",
]


@dataclass(frozen=True)
class VadConfig:
    frame_ms: float = 23.0
    hop_ms: float = 10.0
    #: 语音频带（Hz）
    band_lo: float = 300.0
    band_hi: float = 3400.0
    #: 迟滞判决：分数高于 high 开、低于 low 关
    th_high: float = 0.50
    th_low: float = 0.30
    #: 小于该时长的人声段丢弃（秒）
    min_on: float = 0.15
    #: 小于该时长的静音缝并入人声段（秒）
    min_off: float = 0.20
    #: 平滑中值滤波帧数
    median_frames: int = 5
    #: 判「整首有人声」的最低人声占比与最短人声总时长
    min_ratio: float = 0.02
    min_total_seconds: float = 1.0


@dataclass
class VocalSegment:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class VocalActivity:
    duration: float
    sr: int
    hop: float
    segments: list[VocalSegment] = field(default_factory=list)
    scores: np.ndarray | None = None

    @property
    def vocal_seconds(self) -> float:
        return sum(s.duration for s in self.segments)

    @property
    def vocal_ratio(self) -> float:
        return self.vocal_seconds / self.duration if self.duration > 0 else 0.0

    def has_vocal(self, cfg: VadConfig = VadConfig()) -> bool:
        return self.vocal_ratio >= cfg.min_ratio and self.vocal_seconds >= cfg.min_total_seconds

    def to_dict(self) -> dict:
        return {
            "duration": round(self.duration, 3),
            "vocal_seconds": round(self.vocal_seconds, 3),
            "vocal_ratio": round(self.vocal_ratio, 4),
            "has_vocal": self.has_vocal(),
            "segments": [
                {"start": round(s.start, 3), "end": round(s.end, 3), "duration": round(s.duration, 3)}
                for s in self.segments
            ],
        }


def _frame_scores(mono: np.ndarray, sr: int, cfg: VadConfig) -> tuple[np.ndarray, float]:
    """返回 (每帧分数 0..1, 帧间隔秒)。"""
    frame = max(64, int(round(cfg.frame_ms * sr / 1000.0)))
    hop = max(1, int(round(cfg.hop_ms * sr / 1000.0)))
    if len(mono) < frame:
        return np.zeros(0, dtype=np.float32), hop / sr

    n_frames = 1 + (len(mono) - frame) // hop
    window = np.hanning(frame).astype(np.float32)
    freqs = np.fft.rfftfreq(frame, 1.0 / sr)
    band = (freqs >= cfg.band_lo) & (freqs <= cfg.band_hi)

    rms = np.empty(n_frames, dtype=np.float32)
    flatness = np.empty(n_frames, dtype=np.float32)
    band_ratio = np.empty(n_frames, dtype=np.float32)
    eps = 1e-12

    for i in range(n_frames):
        seg = mono[i * hop : i * hop + frame] * window
        rms[i] = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)) + eps)
        power = np.abs(np.fft.rfft(seg)) ** 2 + eps
        flatness[i] = float(np.exp(np.mean(np.log(power))) / np.mean(power))
        total = float(np.sum(power))
        band_ratio[i] = float(np.sum(power[band]) / total) if total > 0 else 0.0

    db = 20.0 * np.log10(rms + eps)
    # 用「相对本曲峰值 -30dB 的窗口」做电平归一：整首都在唱时电平也接近 1，
    # 不会因为「没有安静段做参照」被压成 0（用 10%/95% 分位差会在全人声文件上塌掉）。
    peak = float(np.percentile(db, 98))
    if peak < -60.0:  # 基本是数字静音，直接判无人声
        return np.zeros(n_frames, dtype=np.float32), hop / sr
    level = np.clip((db - (peak - 30.0)) / 30.0, 0.0, 1.0)

    # 平坦度越低越像谐波/人声（0.01~0.2 常见；噪声/打击 ~0.4~0.9）
    tone = np.clip((0.45 - flatness) / 0.35, 0.0, 1.0)
    # 语音频带占比：低于 0.35 说明能量多在低频乐器或高频，打折
    band_score = np.clip((band_ratio - 0.30) / 0.35, 0.0, 1.0)

    # 谐波性(tone)与语音频带(band)是硬条件：宽带噪声两个都低，分数自然被压到阈值以下，
    # 不会因为「响」就被判成人声。
    score = level * (0.55 * tone + 0.45 * band_score)
    return np.clip(score, 0.0, 1.0).astype(np.float32), hop / sr


def _median_filter(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(x) < k:
        return x
    pad = k // 2
    padded = np.pad(x, pad, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, k)
    return np.median(windows, axis=-1).astype(np.float32)


def _apply_hysteresis(scores: np.ndarray, hop_s: float, cfg: VadConfig) -> list[VocalSegment]:
    active = np.zeros(len(scores), dtype=bool)
    on = False
    for i, s in enumerate(scores):
        if not on and s >= cfg.th_high:
            on = True
        elif on and s < cfg.th_low:
            on = False
        active[i] = on

    # 连续帧 → 段
    segs: list[VocalSegment] = []
    start = None
    for i, a in enumerate(active):
        if a and start is None:
            start = i
        elif not a and start is not None:
            segs.append(VocalSegment(start * hop_s, min((i + 1) * hop_s, len(scores) * hop_s)))
            start = None
    if start is not None:
        segs.append(VocalSegment(start * hop_s, len(scores) * hop_s))

    # 极短静音缝合并
    merged: list[VocalSegment] = []
    for seg in segs:
        if merged and seg.start - merged[-1].end < cfg.min_off:
            merged[-1] = VocalSegment(merged[-1].start, seg.end)
        else:
            merged.append(seg)

    # 极短人声段丢弃
    return [s for s in merged if s.duration >= cfg.min_on]


def detect_vocal_activity(
    vocals: np.ndarray, sr: int, cfg: VadConfig | None = None
) -> VocalActivity:
    """``vocals`` 为 ``[channels, samples]`` float32 的人声轨。"""
    cfg = cfg or VadConfig()
    mono = vocals.mean(axis=0) if vocals.ndim > 1 else vocals
    mono = np.ascontiguousarray(mono, dtype=np.float32)
    duration = len(mono) / sr if sr else 0.0

    scores, hop_s = _frame_scores(mono, sr, cfg)
    if scores.size == 0:
        return VocalActivity(duration=duration, sr=sr, hop=hop_s, segments=[], scores=scores)

    scores = _median_filter(scores, cfg.median_frames)
    segments = _apply_hysteresis(scores, hop_s, cfg)
    return VocalActivity(duration=duration, sr=sr, hop=hop_s, segments=segments, scores=scores)


def format_timeline(act: VocalActivity, max_items: int = 40) -> str:
    """人声时间轴的可读文本（最多列 max_items 段）。"""
    lines = []
    for i, seg in enumerate(act.segments[:max_items], 1):
        lines.append(f"  {i:>2}. {_ts(seg.start)} → {_ts(seg.end)}  ({seg.duration:.2f}s)")
    if len(act.segments) > max_items:
        lines.append(f"  ... 还有 {len(act.segments) - max_items} 段")
    return "\n".join(lines)


def _ts(seconds: float) -> str:
    m, s = divmod(max(0.0, seconds), 60.0)
    return f"{int(m):02d}:{s:05.2f}"
