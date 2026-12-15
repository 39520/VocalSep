"""VAD 判决单元测试：纯 numpy 合成信号，不依赖模型、不需要网络。"""

import numpy as np
import pytest

from vocalsep.vad import VadConfig, detect_vocal_activity, format_timeline

SR = 16000


def vowel(dur: float, f0: float = 180.0, amp: float = 0.35, sr: int = SR) -> np.ndarray:
    """谐波 + 两个共振峰包络，模拟元音（人声的近似）。"""
    t = np.arange(int(sr * dur)) / sr
    out = np.zeros_like(t)
    for k in range(1, 60):
        f = f0 * k
        if f >= sr / 2:
            break
        env = (
            np.exp(-(((f - 700) / 300) ** 2))
            + 0.8 * np.exp(-(((f - 1200) / 400) ** 2))
            + 0.05
        )
        out += env * np.sin(2 * np.pi * f * t + k)
    return (out * (amp / max(np.max(np.abs(out)), 1e-9))).astype(np.float32)


def silence(dur: float, sr: int = SR) -> np.ndarray:
    return np.zeros(int(sr * dur), dtype=np.float32)


def noise(dur: float, amp: float = 0.2, sr: int = SR, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.normal(0.0, amp, int(sr * dur))).astype(np.float32)


def test_silence_has_no_vocal():
    act = detect_vocal_activity(silence(2.0)[None, :], SR)
    assert act.segments == []
    assert act.vocal_ratio == 0.0
    assert not act.has_vocal()


def test_white_noise_is_not_vocal():
    act = detect_vocal_activity(noise(2.0)[None, :], SR)
    assert not act.has_vocal(), f"宽带噪声被误判: ratio={act.vocal_ratio:.3f}"


def test_two_vowel_bursts_are_detected_as_two_segments():
    wave = np.concatenate([vowel(1.0), silence(1.0), vowel(1.0)])
    act = detect_vocal_activity(wave[None, :], SR)

    assert act.has_vocal()
    assert len(act.segments) == 2, [f"{s.start:.2f}-{s.end:.2f}" for s in act.segments]
    assert 1.4 <= act.vocal_seconds <= 2.6
    # 第一段应覆盖开头 1s，第二段应覆盖 2s 之后
    assert act.segments[0].start <= 0.2
    assert act.segments[1].start >= 1.8


def test_stereo_input_supported():
    # 2s 起：has_vocal 要求人声总时长 >= 1s，太短的片段会被判「几乎没有」
    wave = np.stack([vowel(2.0), vowel(2.0) * 0.9])
    act = detect_vocal_activity(wave, SR)
    assert act.has_vocal()
    assert act.vocal_ratio > 0.9


def test_to_dict_and_timeline_are_serializable():
    wave = np.concatenate([vowel(0.8), silence(0.6)])
    act = detect_vocal_activity(wave[None, :], SR)
    d = act.to_dict()
    assert d["duration"] == pytest.approx(1.4, abs=1e-6)
    assert isinstance(d["segments"], list)
    assert set(d) >= {"duration", "vocal_seconds", "vocal_ratio", "has_vocal", "segments"}
    assert "→" in format_timeline(act) or format_timeline(act) == ""


def test_empty_waveform_does_not_crash():
    act = detect_vocal_activity(np.zeros((1, 0), dtype=np.float32), SR)
    assert act.segments == []
    assert act.vocal_ratio == 0.0


def test_vad_config_is_overridable():
    # 阈值抬到 1.0 后，没有任何帧能达到「开」的门槛
    cfg = VadConfig(th_high=1.0, th_low=0.99)
    wave = np.concatenate([vowel(1.0), silence(1.0)])
    act = detect_vocal_activity(wave[None, :], SR, cfg)
    assert act.vocal_seconds == 0.0
