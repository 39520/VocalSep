"""CLI 辅助函数与快路径逻辑测试（不触发模型加载）。"""

from pathlib import Path

import pytest

from vocalsep.cli import expand_inputs, render_report_md, unique_dir
from vocalsep.vad import VocalActivity, VocalSegment


def test_expand_inputs_filters_by_extension(tmp_path):
    (tmp_path / "a.wav").write_bytes(b"x")
    (tmp_path / "b.mp3").write_bytes(b"x")
    (tmp_path / "c.txt").write_text("nope", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "d.flac").write_bytes(b"x")

    flat = expand_inputs([str(tmp_path)], recursive=False)
    assert [p.name for p in flat] == ["a.wav", "b.mp3"]

    deep = expand_inputs([str(tmp_path)], recursive=True)
    assert {p.name for p in deep} == {"a.wav", "b.mp3", "d.flac"}


def test_expand_inputs_reports_missing(capsys):
    assert expand_inputs([str(Path("does/not/exist.wav"))], recursive=False) == []
    assert "找不到输入" in capsys.readouterr().err


def test_unique_dir_avoids_clobber(tmp_path):
    (tmp_path / "song").mkdir()
    (tmp_path / "song_2").mkdir()
    assert unique_dir(tmp_path, "song").name == "song_3"


def test_render_report_contains_verdict():
    act = VocalActivity(
        duration=10.0, sr=44100, hop=0.01,
        segments=[VocalSegment(1.0, 3.0), VocalSegment(5.0, 9.0)],
    )
    report = {
        "file": "x.wav", "duration": 10.0, "model": "htdemucs", "device": "cpu",
        "elapsed_seconds": 20.0, "speed_vs_realtime": 0.5,
    }
    md = render_report_md(report, act)
    assert "有人声" in md
    assert "00:01.00" in md and "00:09.00" in md
    assert "6.00 s" in md  # 人声总时长
