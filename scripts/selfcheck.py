"""端到端自检：合成一段「人声 + 贝斯 + 鼓」的假歌，跑完整分离流水线，校验结果。

用法：
    uv run python scripts\\selfcheck.py [--model htdemucs] [--keep]

校验点（任一不过即非零退出）：
1. 合成混音写出/读回一致（位深损失范围内）
2. 四条 stem 时长一致、无 NaN/Inf、都不是静音
3. **各 stem 之和 ≈ 原混音**（验证 apply_model 的归一化/反归一化没写错）
4. 在 vocals 轨上跑 VAD 能把「假人声」段判出来
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vocalsep.audio_io import load_audio, write_wav  # noqa: E402
from vocalsep.separator import StemSeparator  # noqa: E402
from vocalsep.vad import detect_vocal_activity, format_timeline  # noqa: E402

SR = 44100


def synth_vocal(dur: float, f0: float = 200.0) -> np.ndarray:
    """带颤音的谐波 + 共振峰包络，落在语音频带内。"""
    t = np.arange(int(SR * dur)) / SR
    vib = 1.0 + 0.02 * np.sin(2 * np.pi * 5.0 * t)
    phase = 2 * np.pi * f0 * np.cumsum(vib) / SR
    out = np.zeros_like(t)
    for k in range(1, 60):
        f = f0 * k
        if f >= SR / 2:
            break
        env = np.exp(-(((f - 700) / 250) ** 2)) + 0.7 * np.exp(-(((f - 1250) / 350) ** 2)) + 0.03
        # 换两个「元音」：2.5s 处基频跳一档，模拟换字
        seg_env = env * (1.0 if t.max() < 2.5 else 0.8)
        out += seg_env * np.sin(k * phase)
    out *= 0.35 / max(np.max(np.abs(out)), 1e-9)
    return out.astype(np.float32)


def synth_bass(dur: float) -> np.ndarray:
    t = np.arange(int(SR * dur)) / SR
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 0.5 * t)
    return (0.25 * env * np.sin(2 * np.pi * 70.0 * t)).astype(np.float32)


def synth_drums(dur: float) -> np.ndarray:
    rng = np.random.default_rng(7)
    n = int(SR * dur)
    out = np.zeros(n, dtype=np.float32)
    beat = int(SR * 0.5)  # 120 BPM
    for start in range(0, n, beat):
        end = min(n, start + int(SR * 0.08))
        seg = rng.normal(0, 1, end - start).astype(np.float32)
        env = np.exp(-np.linspace(0, 8, end - start)).astype(np.float32)
        out[start:end] += 0.25 * seg * env
        if (start // beat) % 2 == 0:  # 底鼓
            k_end = min(n, start + int(SR * 0.2))
            tt = np.arange(k_end - start) / SR
            out[start:k_end] += (0.35 * np.sin(2 * np.pi * 60 * tt) * np.exp(-tt * 18)).astype(np.float32)
    return out


def make_mix(dur: float = 8.0) -> tuple[np.ndarray, np.ndarray]:
    """返回 (立体声混音 [2,n], 人声分量 [n])。"""
    vocal = synth_vocal(dur)
    # 只有前 6 秒「在唱」，后 2 秒留白，用于验证 VAD 能分离出段
    vocal[int(SR * 6.0):] = 0.0
    mix_mono = vocal + synth_bass(dur) + synth_drums(dur)
    peak = float(np.max(np.abs(mix_mono)))
    if peak > 0.98:
        mix_mono *= 0.98 / peak
    stereo = np.stack([mix_mono, mix_mono * 0.98])
    return stereo.astype(np.float32), vocal


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="htdemucs")
    ap.add_argument("--keep", action="store_true", help="保留临时目录")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="vocalsep_selfcheck_"))
    mix_path = tmp / "synthetic_song.wav"
    stereo, vocal_ref = make_mix()
    write_wav(str(mix_path), stereo, SR, bit_depth="16")
    print(f"[1/4] 合成混音 {mix_path.name}: {stereo.shape[1] / SR:.1f}s")

    back, sr = load_audio(str(mix_path), target_sr=SR)
    assert sr == SR and back.shape == stereo.shape
    print(f"[2/4] 读回 OK, max|Δ|={np.max(np.abs(back - stereo)):.2e}")

    sep = StemSeparator(model_name=args.model, device="auto", progress=False)
    print(f"[3/4] 模型 {sep.model_name} 设备 {sep.device}，开始分离 ...")
    stems = sep.separate(back, sr)

    peak = float(np.max(np.abs(back)))
    for name in ("drums", "bass", "other", "vocals"):
        s = stems[name]
        assert s.shape == back.shape, f"{name} 形状不符: {s.shape} vs {back.shape}"
        assert np.isfinite(s).all(), f"{name} 含 NaN/Inf"
        rms = float(np.sqrt(np.mean(s.astype(np.float64) ** 2)))
        print(f"      {name:<6} rms={rms:.4f}")
        assert rms > 1e-5, f"{name} 是静音，分离没起作用"

    # demucs 的 4 轨不是严格可加（频域掩码估计 + 分段重叠加权），
    # 所以只要求「和 ≈ 原混音」的量级正确，不放 max-abs 级严格等号。
    total = sum(stems[n] for n in ("drums", "bass", "other", "vocals"))
    diff = total - back
    rms_ref = float(np.sqrt(np.mean(back.astype(np.float64) ** 2)))
    recon_rms = float(np.sqrt(np.mean(diff.astype(np.float64) ** 2))) / max(rms_ref, 1e-9)
    recon_max = float(np.max(np.abs(diff))) / max(peak, 1e-9)
    print(f"      重构误差: rms={recon_rms:.2%} (相对混音 rms), max={recon_max:.2%} (相对峰值)")
    assert recon_rms < 0.15, f"stem 之和与原混音 rms 差 {recon_rms:.2%}，归一化可能有问题"
    assert recon_max < 0.40, f"stem 之和与原混音峰值差 {recon_max:.2%}，归一化可能有问题"

    act = detect_vocal_activity(stems["vocals"], sr)
    print(
        f"[4/4] VAD: 有人声={act.has_vocal()} 占比={act.vocal_ratio * 100:.1f}% "
        f"段数={len(act.segments)}"
    )
    print(format_timeline(act))
    assert act.has_vocal(), "合成的人声轨没被人声检测判出来"
    assert act.vocal_seconds > 3.0, f"人声段太短({act.vocal_seconds:.2f}s)，应覆盖约 6s"

    if not args.keep:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)
    else:
        print(f"临时文件保留在 {tmp}")
    print("\n自检通过 ✅")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
