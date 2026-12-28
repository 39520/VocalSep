"""人声「语气 / 情绪」识别：SenseVoiceSmall 的 ONNX 量化模型。

模型由 funasr-onnx 已有的依赖（onnxruntime）直接跑，不新增 Python 包。
SenseVoice 的输出字符串头部自带标签，例如::

    <|zh|><|NEUTRAL|><|Speech|><|woitn|>今天天气不错

第二段就是情绪：HAPPY / SAD / ANGRY / NEUTRAL / FEARFUL / DISGUSTED /
SURPRISED / OTHER。这里把它映射成中文目录名（见 ``EMOTION_LABELS``），
由 ``speech.process_vocals`` 放到 ``speaker_N/<情绪>/NNNN_文字.wav``。

注意：
- 这是「声音语气」的分类（训练素材是**说话**），不是心理判断，也没有置信度。
- 唱歌、带混响/和声的人声准确率会明显低于正常说话。
- 句子太短（<1 秒）时情绪信息不足，标签仅作参考。
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .speech import SR16, SpeechError, _download

SENSEVOICE_REPO = "iic/SenseVoiceSmall-onnx"
SENSEVOICE_FILES = (
    "model_quant.onnx",
    "am.mvn",
    "config.yaml",
    "configuration.json",
    "tokens.json",
    "chn_jpn_yue_eng_ko_spectok.bpe.model",
)

# 模型输出的 8 个标签 → 中文文件夹名。顺序就是 segments.md / 汇总里的类别。
EMOTION_LABELS = {
    "ANGRY": "生气",
    "SAD": "沮丧",
    "NEUTRAL": "平静",
    "HAPPY": "开心",
    "FEARFUL": "害怕",
    "DISGUSTED": "厌恶",
    "SURPRISED": "惊讶",
    "OTHER": "其他",
}
UNKNOWN_LABEL = "未知"

_TAG_RE = re.compile(
    r"<\|(HAPPY|SAD|ANGRY|NEUTRAL|FEARFUL|DISGUSTED|SURPRISED|OTHER)\|>",
    re.IGNORECASE,
)


def parse_emotion_tag(raw: str) -> str:
    """从 SenseVoice 输出里取出情绪标签（大写英文），找不到返回空串。"""
    m = _TAG_RE.search(raw or "")
    return m.group(1).upper() if m else ""


def emotion_label(tag: str) -> str:
    """英文标签 → 中文目录名；未知一律归到「未知」。"""
    return EMOTION_LABELS.get((tag or "").upper(), UNKNOWN_LABEL)


def ensure_sensevoice(models_dir: Path, log=None) -> Path:
    """确保 SenseVoice ONNX 模型在本地；返回模型目录。缺哪个下哪个。"""
    say = log or (lambda _m: None)
    target = Path(models_dir) / "sensevoice"
    if all((target / f).is_file() and (target / f).stat().st_size > 0 for f in SENSEVOICE_FILES):
        return target
    target.mkdir(parents=True, exist_ok=True)
    base = f"https://www.modelscope.cn/models/{SENSEVOICE_REPO}/resolve/master"
    for name in SENSEVOICE_FILES:
        dst = target / name
        if dst.is_file() and dst.stat().st_size > 0:
            continue
        say(f"下载情绪模型 {name} …")
        try:
            _download(f"{base}/{name}", dst)
        except Exception as exc:
            raise SpeechError(
                f"情绪模型下载失败（{name}）：{type(exc).__name__}: {exc}。"
                f"可以手动下载后放到 {target}"
            ) from exc
    return target


class EmotionTagger:
    """对 16k 单声道语音片段判情绪。

    接口与 ``speech.SpeakerTagger`` 平行：``ensure()`` 预加载（失败会抛
    ``SpeechError``），``predict(audio16)`` 返回 ``(中文情绪名, 原始标签)``。
    """

    def __init__(self, models_dir: Path | str | None = None) -> None:
        self.models_dir = Path(models_dir) if models_dir else Path(".models")
        self._run = None

    def ensure(self) -> None:
        if self._run is not None:
            return
        try:
            from funasr_onnx import SenseVoiceSmall
        except ImportError as exc:
            raise SpeechError("情绪识别需要 funasr-onnx：pip install funasr-onnx") from exc
        model_dir = ensure_sensevoice(self.models_dir)
        try:
            self._run = SenseVoiceSmall(model_dir=str(model_dir), quantize=True)
        except Exception as exc:
            raise SpeechError(f"SenseVoice 加载失败：{type(exc).__name__}: {exc}") from exc

    def predict(self, audio16: np.ndarray) -> tuple[str, str]:
        """返回 (中文情绪名, 原始英文标签)；识别不出标签时标签为空。"""
        self.ensure()
        clip = np.ascontiguousarray(audio16, dtype=np.float32)
        if clip.size == 0:
            return UNKNOWN_LABEL, ""
        if clip.size < int(0.1 * SR16):  # 太短：补 0 到 0.1s，避免前端报空
            clip = np.pad(clip, (0, int(0.1 * SR16) - clip.size))
        try:
            result = self._run(clip, language="auto", textnorm="woitn")
        except Exception as exc:
            raise SpeechError(f"情绪识别失败：{type(exc).__name__}: {exc}") from exc
        raw = str(result[0]) if result else ""
        tag = parse_emotion_tag(raw)
        return emotion_label(tag), tag
