"""把 make_speech.ps1 生成的单句 wav 拼成一条「两人对话」测试音频。

输出：<out>/dialog.wav（44.1k 立体声，句间 0.45s 静音），模拟真实输入。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
GAP = 0.45


def resample(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to:
        return x
    n = int(round(len(x) * sr_to / sr_from))
    idx = np.linspace(0, len(x) - 1, n, dtype=np.float64)
    return np.interp(idx, np.arange(len(x)), x).astype(np.float32)


def shift_pitch(x: np.ndarray, sr: int, factor: float) -> np.ndarray:
    """用 librosa 做变调（时长不变），造「第二个人」的音色。

    注意别用「先降采样再升采样」那种写法：那只是变速又变回来，音色其实是原样。
    """
    if abs(factor - 1.0) < 1e-3:
        return x
    import librosa

    n_steps = 12.0 * np.log2(factor)
    return librosa.effects.pitch_shift(y=x, sr=sr, n_steps=n_steps).astype(np.float32)


def main() -> int:
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "output/speech")
    factor = float(sys.argv[2]) if len(sys.argv) > 2 else 0.82
    name = sys.argv[3] if len(sys.argv) > 3 else "dialog.wav"
    raw = out_dir / "raw"
    files = sorted(raw.glob("*.wav"), key=lambda p: int(p.stem.split("_")[-1]))
    if not files:
        print(f"{raw} 里没有 wav，先跑 scripts\\make_speech.ps1")
        return 1

    pieces: list[np.ndarray] = []
    marks: list[tuple[str, float, float]] = []
    cursor = 0.0
    for path in files:
        data, sr = sf.read(str(path), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        data = resample(data, sr, SR)
        speaker = path.stem.split("_")[0]
        if speaker == "B":
            data = shift_pitch(data, SR, factor)  # 造第二个人的音色
        start = cursor
        pieces.append(data)
        marks.append((speaker, round(start, 2), round(start + len(data) / SR, 2)))
        pieces.append(np.zeros(int(GAP * SR), dtype=np.float32))
        cursor += len(data) / SR + GAP

    mono = np.concatenate(pieces)
    stereo = np.stack([mono, mono])
    target = out_dir / name
    sf.write(str(target), np.clip(stereo.T, -1, 1), SR, subtype="PCM_16")
    print(f"写出 {target}  {mono.size / SR:.1f}s")
    print("真实分段（用来核对自动切分）：")
    for speaker, start, end in marks:
        print(f"  {speaker}  {start:6.2f}s - {end:6.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
