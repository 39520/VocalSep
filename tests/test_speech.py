"""speech 模块的单元测试：切句、命名、聚类。

不依赖任何模型文件：只测纯算法部分，保证没网/没下模型时也能跑。
"""

from __future__ import annotations

import numpy as np

from vocalsep.speech import (
    SR16,
    SplitConfig,
    cluster_speakers,
    sanitize_filename,
    split_sentences,
    to_16k_mono,
)


def tone(seconds: float, freq: float = 220.0, amp: float = 0.3) -> np.ndarray:
    n = int(seconds * SR16)
    t = np.arange(n) / SR16
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SR16), dtype=np.float32)


def test_split_two_tone_bursts() -> None:
    mono = np.concatenate([tone(2.0), silence(1.0), tone(2.0)])
    spans = split_sentences(mono, SplitConfig())
    assert len(spans) == 2
    assert spans[0][0] < 0.2 and 1.9 < spans[0][1] < 2.3
    assert 2.8 < spans[1][0] < 3.2


def test_short_gap_is_merged() -> None:
    mono = np.concatenate([tone(1.5), silence(0.12), tone(1.5)])
    spans = split_sentences(mono, SplitConfig())
    assert len(spans) == 1


def test_min_len_filters_blip() -> None:
    mono = np.concatenate([tone(0.15), silence(1.0), tone(2.0)])
    spans = split_sentences(mono, SplitConfig(min_len=0.6))
    assert len(spans) == 1
    assert spans[0][0] > 0.8


def test_max_len_splits_long_speech() -> None:
    mono = tone(20.0)
    spans = split_sentences(mono, SplitConfig(max_len=8.0))
    assert len(spans) >= 2
    assert all(e - s <= 8.05 for s, e in spans)


def test_silence_gives_nothing() -> None:
    assert split_sentences(silence(3.0), SplitConfig()) == []


def test_to_16k_mono_downmixes_and_resamples() -> None:
    stereo = np.stack([tone(1.0), tone(1.0)])
    out = to_16k_mono(stereo, SR16)
    assert out.ndim == 1
    assert abs(len(out) - SR16) < 10
    # 1 秒 44.1k 音频换成 16k 后仍是 1 秒
    n44 = 44100
    hi = to_16k_mono(np.stack([np.zeros(n44, np.float32), np.zeros(n44, np.float32)]), 44100)
    assert abs(len(hi) - SR16) < 40


def test_sanitize_filename_strips_illegal() -> None:
    assert "/" not in sanitize_filename("a/b\\c:d*e?f")
    assert sanitize_filename("") == "未识别"
    assert sanitize_filename("   ") == "未识别"
    long = sanitize_filename("一" * 100)
    assert len(long) <= 40


def test_sanitize_filename_keeps_chinese() -> None:
    name = sanitize_filename("大家好今天我们来聊聊人声分离")
    assert name == "大家好今天我们来聊聊人声分离"


def _vec(center: np.ndarray, noise: float = 0.02, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = center + rng.normal(0, noise, center.shape)
    return (v / np.linalg.norm(v)).astype(np.float32)


def test_cluster_two_speakers() -> None:
    a = np.zeros(192, dtype=np.float32)
    a[0] = 1.0
    b = np.zeros(192, dtype=np.float32)
    b[1] = 1.0
    vecs = [_vec(a, seed=1), _vec(b, seed=2), _vec(a, seed=3), _vec(b, seed=4)]
    labels, info = cluster_speakers(vecs)
    assert info["speakers"] == 2
    assert labels[0] == labels[2] and labels[1] == labels[3]
    assert labels[0] != labels[1]


def test_cluster_single_speaker_when_no_structure() -> None:
    rng = np.random.default_rng(42)
    vecs = []
    for _ in range(6):
        v = rng.normal(0, 1, 192).astype(np.float32)
        vecs.append((v / np.linalg.norm(v)).astype(np.float32))
    labels, info = cluster_speakers(vecs)
    assert len(labels) == 6
    assert info["speakers"] == 1
    assert set(labels) == {0}


def test_cluster_single_item() -> None:
    v = np.zeros(192, dtype=np.float32)
    v[3] = 1.0
    labels, info = cluster_speakers([v])
    assert labels == [0] and info["n_segments"] == 1
