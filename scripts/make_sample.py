"""生成演示用音频（合成的人声 + 贝斯 + 鼓），同时写 wav 和 mp3。

用途：没有现成素材时快速验证流水线；也用来验证 mp3 解码路径（本机没装 ffmpeg）。

    uv run python scripts\\make_sample.py --out output\\demo --seconds 10
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

SR = 44100


def _vocal(dur: float, sr: int) -> np.ndarray:
    t = np.arange(int(sr * dur)) / sr
    vib = 1.0 + 0.02 * np.sin(2 * np.pi * 5.0 * t)
    phase = 2 * np.pi * 200.0 * np.cumsum(vib) / sr
    out = np.zeros_like(t)
    for k in range(1, 60):
        f = 200.0 * k
        if f >= sr / 2:
            break
        env = np.exp(-(((f - 700) / 250) ** 2)) + 0.7 * np.exp(-(((f - 1250) / 350) ** 2)) + 0.03
        out += env * np.sin(k * phase)
    out *= 0.35 / max(np.max(np.abs(out)), 1e-9)
    return out.astype(np.float32)


def _bass(dur: float, sr: int) -> np.ndarray:
    t = np.arange(int(sr * dur)) / sr
    return (0.25 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.5 * t)) * np.sin(2 * np.pi * 70.0 * t)).astype(np.float32)


def _drums(dur: float, sr: int) -> np.ndarray:
    rng = np.random.default_rng(7)
    n = int(sr * dur)
    out = np.zeros(n, dtype=np.float32)
    beat = int(sr * 0.5)
    for start in range(0, n, beat):
        end = min(n, start + int(sr * 0.08))
        env = np.exp(-np.linspace(0, 8, end - start)).astype(np.float32)
        out[start:end] += 0.25 * rng.normal(0, 1, end - start).astype(np.float32) * env
        if (start // beat) % 2 == 0:
            k_end = min(n, start + int(sr * 0.2))
            tt = np.arange(k_end - start) / sr
            out[start:k_end] += (0.35 * np.sin(2 * np.pi * 60 * tt) * np.exp(-tt * 18)).astype(np.float32)
    return out


def build(seconds: float, sr: int = SR) -> np.ndarray:
    """返回 [samples, 2] 的 float32 立体声。"""
    vocal = _vocal(seconds, sr)
    vocal[int(sr * seconds * 0.75) :] = 0.0  # 结尾留白，方便看 VAD 分段
    mono = vocal + _bass(seconds, sr) + _drums(seconds, sr)
    peak = float(np.max(np.abs(mono)))
    if peak > 0.95:
        mono *= 0.95 / peak
    return np.stack([mono, mono * 0.98], axis=1).astype(np.float32)


def write_mp3(path: Path, wav: np.ndarray, sr: int) -> None:
    import lameenc

    enc = lameenc.Encoder()
    enc.set_bit_rate(192)
    enc.set_in_sample_rate(sr)
    enc.set_channels(wav.shape[1])
    enc.set_quality(2)
    pcm = np.clip(wav, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype("<i2")
    data = enc.encode(pcm16.tobytes()) + enc.flush()
    path.write_bytes(bytes(data))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output/demo", help="输出目录")
    ap.add_argument("--seconds", type=float, default=10.0)
    args = ap.parse_args()

    import soundfile as sf

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    wav = build(args.seconds)
    wav_path = out / "demo_song.wav"
    mp3_path = out / "demo_song.mp3"

    sf.write(str(wav_path), wav, SR, subtype="PCM_16")
    write_mp3(mp3_path, wav, SR)

    print(f"wav: {wav_path}  ({wav_path.stat().st_size / 1e6:.1f} MB)")
    print(f"mp3: {mp3_path}  ({mp3_path.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
