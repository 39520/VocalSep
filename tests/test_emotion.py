"""情绪模块的单元测试：标签解析 + 落盘目录结构。

不依赖模型文件和网络：情绪/说话人/转写都用假对象代替。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vocalsep.emotion import EMOTION_LABELS, UNKNOWN_LABEL, emotion_label, parse_emotion_tag
from vocalsep.speech import SR16, SplitConfig, process_vocals


def test_parse_emotion_tag_from_sensevoice_output() -> None:
    raw = "<|zh|><|ANGRY|><|Speech|><|woitn|>你怎么又这样"
    assert parse_emotion_tag(raw) == "ANGRY"


def test_parse_emotion_tag_case_and_missing() -> None:
    assert parse_emotion_tag("<|happy|>") == "HAPPY"
    assert parse_emotion_tag("no tag here") == ""
    assert parse_emotion_tag("") == ""


def test_emotion_label_mapping() -> None:
    assert emotion_label("ANGRY") == "生气"
    assert emotion_label("SAD") == "沮丧"
    assert emotion_label("NEUTRAL") == "平静"
    assert emotion_label("nonsense") == UNKNOWN_LABEL
    assert {"生气", "沮丧", "平静"} <= set(EMOTION_LABELS.values())


class _FakeTranscriber:
    def transcribe(self, audio16, language=None):
        return "测试句子", "zh", 1.0


class _FakeSpeaker:
    backend = "fake"

    def __init__(self) -> None:
        self._n = 0

    def embed(self, audio16):
        self._n += 1
        v = np.zeros(192, dtype=np.float32)
        v[0 if self._n % 2 else 1] = 1.0
        return v


class _FakeEmotion:
    def __init__(self) -> None:
        self.calls = 0
        self._labels = ["生气", "沮丧"]

    def ensure(self) -> None:
        pass

    def predict(self, audio16):
        label = self._labels[self.calls % 2]
        self.calls += 1
        return label, "ANGRY"


def _tone(seconds: float, freq: float = 220.0) -> np.ndarray:
    n = int(seconds * SR16)
    t = np.arange(n) / SR16
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _four_bursts() -> np.ndarray:
    silence = np.zeros(int(0.8 * SR16), dtype=np.float32)
    mono = np.concatenate([_tone(1.5), silence, _tone(1.5), silence, _tone(1.5), silence, _tone(1.5)])
    return np.stack([mono, mono])


def test_process_vocals_groups_by_speaker_then_emotion(tmp_path: Path) -> None:
    report = process_vocals(
        _four_bursts(), SR16, tmp_path, SplitConfig(speakers="auto"),
        transcriber=_FakeTranscriber(), tagger=_FakeSpeaker(), emotion_tagger=_FakeEmotion(),
    )
    assert report["emotion_enabled"] is True
    assert report["emotion_count"] == {"生气": 2, "沮丧": 2}
    assert report["speaker_count"] == 2
    for row in report["sentences"]:
        parts = Path(row["file"]).parts
        assert len(parts) == 3
        assert parts[0].startswith("speaker_")
        assert parts[1] in ("生气", "沮丧")
        assert (tmp_path / row["file"]).is_file()
        assert row["emotion_tag"] == "ANGRY"
    md = (tmp_path / "segments.md").read_text(encoding="utf-8")
    assert "情绪" in md and "生气" in md


def test_process_vocals_keeps_old_layout_without_emotion(tmp_path: Path) -> None:
    report = process_vocals(
        _four_bursts(), SR16, tmp_path, SplitConfig(speakers="auto"),
        transcriber=_FakeTranscriber(), tagger=_FakeSpeaker(),
    )
    assert report["emotion_enabled"] is False
    assert report["emotion_count"] == {}
    for row in report["sentences"]:
        assert len(Path(row["file"]).parts) == 2
        assert row["emotion"] == ""
        assert (tmp_path / row["file"]).is_file()
