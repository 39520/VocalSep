"""音频读写单元测试：不依赖模型与网络。"""

import numpy as np
import pytest

from vocalsep.audio_io import (
    AudioLoadError,
    load_audio,
    resample,
    to_model_channels,
    write_wav,
)


def _tone(freq=440.0, dur=0.5, sr=44100, ch=2, amp=0.2):
    t = np.arange(int(sr * dur)) / sr
    mono = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return np.stack([mono] * ch)


def test_write_then_read_roundtrip(tmp_path):
    sr = 44100
    wav = _tone(sr=sr)
    path = tmp_path / "t.wav"
    write_wav(str(path), wav, sr, bit_depth="24")

    back, got_sr = load_audio(str(path), target_sr=None)
    assert got_sr == sr
    assert back.shape == wav.shape
    assert np.max(np.abs(back - wav)) < 1e-3


def test_load_audio_resamples_by_default(tmp_path):
    sr = 22050
    wav = _tone(sr=sr, dur=0.5)
    path = tmp_path / "t.wav"
    write_wav(str(path), wav, sr)

    back, got_sr = load_audio(str(path), target_sr=44100)
    assert got_sr == 44100
    assert abs(back.shape[1] - int(0.5 * 44100)) <= 2


def test_resample_keeps_shape_semantics():
    wav = _tone(sr=48000, dur=0.25)
    out = resample(wav, 48000, 16000)
    assert out.shape[0] == 2
    assert abs(out.shape[1] - int(0.25 * 16000)) <= 2


def test_to_model_channels_mono_to_stereo():
    mono = np.zeros((1, 100), dtype=np.float32)
    out = to_model_channels(mono, 2)
    assert out.shape == (2, 100)


def test_to_model_channels_stereo_to_mono():
    st = np.ones((2, 100), dtype=np.float32)
    out = to_model_channels(st, 1)
    assert out.shape == (1, 100)
    assert out[0, 0] == pytest.approx(1.0)


def test_missing_file_raises_readable_error(tmp_path):
    with pytest.raises(AudioLoadError) as ei:
        load_audio(str(tmp_path / "nope.wav"))
    assert "无法解码" in str(ei.value)


def test_bad_bit_depth_rejected(tmp_path):
    with pytest.raises(ValueError):
        write_wav(str(tmp_path / "x.wav"), _tone(dur=0.1), 44100, bit_depth="12")
