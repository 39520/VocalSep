"""vocalsep 命令行入口。

    vocalsep separate <文件或目录...>   分离出 vocals / accompaniment（+ 报告）
    vocalsep detect   <文件或目录...>   只判断有没有人声、什么时候有人声
    vocalsep split    <文件或目录...>   逐句切分 + 按识别出的文字命名 + 按说话人分文件夹
    vocalsep info                       打印环境与模型缓存状态
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import __version__
from .audio_io import AudioLoadError, load_audio, write_wav
from .separator import MODEL_SR, SeparateError, StemSeparator, pick_device
from .vad import VadConfig, detect_vocal_activity, format_timeline

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".wma", ".aiff", ".aif", ".opus", ".mp4"}


# --------------------------------------------------------------------------- 输入展开


def expand_inputs(paths: list[str], recursive: bool) -> list[Path]:
    files: list[Path] = []
    missing: list[str] = []
    for raw in paths:
        p = Path(raw).expanduser()
        if p.is_dir():
            it = p.rglob("*") if recursive else p.glob("*")
            files += [q for q in sorted(it) if q.is_file() and q.suffix.lower() in AUDIO_EXTS]
        elif p.is_file():
            files.append(p)
        else:
            missing.append(raw)
    if missing:
        print(f"[错误] 找不到输入: {', '.join(missing)}", file=sys.stderr)
    return files


def unique_dir(base: Path, name: str) -> Path:
    out = base / name
    if not out.exists():
        return out
    i = 2
    while (base / f"{name}_{i}").exists():
        i += 1
    return base / f"{name}_{i}"


# --------------------------------------------------------------------------- 分离流水线


def process_file(
    path: Path,
    *,
    separator: StemSeparator,
    two_stems: bool,
    out_root: Path | None,
    bit_depth: str,
    write_stems: bool,
    write_report: bool,
    vad_cfg: VadConfig,
    verbose: bool = True,
) -> dict:
    """处理单个文件：返回结果字典（含人声活动报告）。失败抛异常由调用方收集。"""
    t0 = time.perf_counter()
    wav, sr = load_audio(str(path), target_sr=MODEL_SR)
    dur_in = wav.shape[1] / sr
    if verbose:
        print(f"  读取 {path.name}: {dur_in:.1f}s, {wav.shape[0]}ch @ {sr}Hz", flush=True)

    stems = separator.separate(wav, sr)
    vocals = stems["vocals"]

    act = detect_vocal_activity(vocals, sr, vad_cfg)
    elapsed = time.perf_counter() - t0

    out_dir: Path | None = None
    if write_stems or write_report:
        out_dir = unique_dir(out_root, path.stem)
        out_dir.mkdir(parents=True, exist_ok=True)

    written: list[str] = []
    if write_stems:
        assert out_dir is not None
        if two_stems:
            write_wav(str(out_dir / "vocals.wav"), vocals, sr, bit_depth=bit_depth)
            write_wav(str(out_dir / "accompaniment.wav"), stems["accompaniment"], sr, bit_depth=bit_depth)
            written = ["vocals.wav", "accompaniment.wav"]
        else:
            for name in ("drums", "bass", "other", "vocals"):
                write_wav(str(out_dir / f"{name}.wav"), stems[name], sr, bit_depth=bit_depth)
                written = ["drums.wav", "bass.wav", "other.wav", "vocals.wav"]
        if verbose:
            print(f"  写出 {out_dir}", flush=True)

    report = {
        "file": str(path),
        "model": separator.model_name,
        "device": separator.device,
        "duration": round(act.duration, 3),
        "sample_rate": sr,
        "elapsed_seconds": round(elapsed, 2),
        "speed_vs_realtime": round(act.duration / elapsed, 2) if elapsed > 0 else 0.0,
        "two_stems": two_stems,
        "stems_written": written,
        "vocal": act.to_dict(),
    }

    if write_report and out_dir is not None:
        (out_dir / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_dir / "report.md").write_text(render_report_md(report, act), encoding="utf-8")

    return report


def render_report_md(report: dict, act) -> str:
    verdict = "有人声" if act.vocal_ratio >= VadConfig().min_ratio and act.has_vocal() else "几乎没有人声"
    lines = [
        f"# 人声报告 — {Path(report['file']).name}",
        "",
        "| 项目 | 值 |",
        "| --- | --- |",
        f"| 判断 | **{verdict}** |",
        f"| 时长 | {report['duration']} s |",
        f"| 人声时长 | {act.vocal_seconds:.2f} s |",
        f"| 人声占比 | {act.vocal_ratio * 100:.1f}% |",
        f"| 人声段数 | {len(act.segments)} |",
        f"| 模型 / 设备 | {report['model']} / {report['device']} |",
        f"| 处理耗时 | {report['elapsed_seconds']} s（{report['speed_vs_realtime']}x 实时） |",
        "",
        "## 人声时间轴",
        "",
        "```",
        format_timeline(act) or "  （未检测到人声段）",
        "```",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- 子命令


def cmd_separate(args: argparse.Namespace) -> int:
    files = expand_inputs(args.inputs, args.recursive)
    if not files:
        print("[错误] 没有可处理的音频文件", file=sys.stderr)
        return 2

    out_root = Path(args.out).expanduser() if args.out else Path.cwd() / "output"
    separator = StemSeparator(
        model_name=args.model, device=args.device, shifts=args.shifts,
        overlap=args.overlap, jobs=args.jobs, progress=args.progress,
    )
    print(f"模型 {separator.model_name} / 设备 {separator.device} / 共 {len(files)} 个文件", flush=True)

    ok, failed = [], []
    for i, path in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {path.name}", flush=True)
        try:
            report = process_file(
                path, separator=separator, two_stems=args.stems == 2, out_root=out_root,
                bit_depth=args.bit_depth, write_stems=not args.no_stems,
                write_report=not args.no_report, vad_cfg=VadConfig(),
            )
            ok.append(report)
            v = report["vocal"]
            print(
                f"  人声: {'有' if v['has_vocal'] else '无'}  "
                f"占比 {v['vocal_ratio'] * 100:.1f}%  {len(v['segments'])} 段  "
                f"耗时 {report['elapsed_seconds']}s", flush=True,
            )
        except (AudioLoadError, SeparateError) as exc:
            failed.append((path, str(exc)))
            print(f"  [失败] {exc}", file=sys.stderr, flush=True)

    print(f"\n完成 {len(ok)} 个，失败 {len(failed)} 个。输出目录: {out_root}")
    for p, err in failed:
        print(f"  失败: {p} -> {err}", file=sys.stderr)
    return 0 if not failed else 1


def cmd_detect(args: argparse.Namespace) -> int:
    files = expand_inputs(args.inputs, args.recursive)
    if not files:
        print("[错误] 没有可处理的音频文件", file=sys.stderr)
        return 2

    separator = StemSeparator(
        model_name=args.model, device=args.device, shifts=args.shifts,
        overlap=args.overlap, jobs=args.jobs, progress=False,
    )
    rows, failed = [], []
    for i, path in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {path.name} ...", end="" if args.quiet else "\n", flush=True)
        try:
            wav, sr = load_audio(str(path), target_sr=MODEL_SR)
            stems = separator.separate(wav, sr)
            act = detect_vocal_activity(stems["vocals"], sr, VadConfig())
            rows.append({
                "file": str(path),
                "duration": round(act.duration, 2),
                "has_vocal": act.has_vocal(),
                "vocal_ratio": round(act.vocal_ratio, 4),
                "segments": len(act.segments),
                "vocal": act.to_dict(),
            })
            print(f"  人声: {'有' if act.has_vocal() else '无'}  占比 {act.vocal_ratio * 100:.1f}%", flush=True)
        except (AudioLoadError, SeparateError) as exc:
            failed.append((path, str(exc)))
            print(f"  [失败] {exc}", file=sys.stderr, flush=True)

    if rows and not args.quiet:
        print("\n| 文件 | 时长 | 人声 | 占比 | 段数 |")
        print("| --- | --- | --- | --- | --- |")
        for r in rows:
            print(f"| {Path(r['file']).name} | {r['duration']}s | {'有' if r['has_vocal'] else '无'} | "
                  f"{r['vocal_ratio'] * 100:.1f}% | {r['segments']} |")

    if args.json:
        Path(args.json).expanduser().write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\nJSON 报告: {args.json}")
    return 0 if not failed else 1


def cmd_split(args: argparse.Namespace) -> int:
    from .speech import (
        SpeakerTagger,
        SpeechError,
        SplitConfig,
        Transcriber,
        models_root,
        process_vocals,
    )

    files = expand_inputs(args.inputs, args.recursive)
    if not files:
        print("[错误] 没有可处理的音频文件", file=sys.stderr)
        return 2

    out_root = Path(args.out).expanduser() if args.out else Path.cwd() / "output"
    cfg = SplitConfig(
        min_len=args.min_len,
        max_len=args.max_len,
        gap=args.gap,
        clip_sr="orig" if args.clip_sr == "orig" else int(args.clip_sr),
        language=None if args.language in ("", "auto") else args.language,
        asr_model=args.whisper,
        speakers="auto" if args.speakers == "auto" else int(args.speakers),
        max_speakers=args.max_speakers,
    )
    models_dir = models_root()

    transcriber = None if args.no_text else Transcriber(
        backend=args.asr, models_dir=models_dir, whisper_model=args.whisper
    )
    tagger = None if args.no_speakers else SpeakerTagger(models_dir)
    emotion_tagger = None
    if args.emotion:
        from .emotion import EmotionTagger

        emotion_tagger = EmotionTagger(models_dir)
    separator = None

    ok, failed = [], []
    for i, path in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {path.name}", flush=True)
        try:
            wav, sr = load_audio(str(path), target_sr=MODEL_SR)
            if args.no_separate:
                vocals = wav
            else:
                if separator is None:
                    separator = StemSeparator(
                        model_name=args.model, device=args.device, shifts=args.shifts,
                        overlap=args.overlap, jobs=args.jobs, progress=args.progress,
                    )
                    print(f"  分离模型 {separator.model_name} / {separator.device}", flush=True)
                vocals = separator.separate(wav, sr)["vocals"]

            out_dir = unique_dir(out_root, path.stem)
            if not args.no_separate and args.save_vocals:
                out_dir.mkdir(parents=True, exist_ok=True)
                write_wav(str(out_dir / "vocals.wav"), vocals, sr, bit_depth=args.bit_depth)

            report = process_vocals(
                vocals, sr, out_dir, cfg,
                transcriber=transcriber, tagger=tagger,
                emotion_tagger=emotion_tagger, log=lambda m: print(m, flush=True),
            )
            ok.append(report)
            emo = report.get("emotion_count") or {}
            emo_txt = ("  情绪 " + "、".join(f"{k}{v}句" for k, v in emo.items())) if emo else ""
            print(f"  → {out_dir}   {report['speaker_count']} 个说话人 / {len(report['sentences'])} 句{emo_txt}",
                  flush=True)
        except (AudioLoadError, SeparateError, SpeechError) as exc:
            failed.append((path, str(exc)))
            print(f"  [失败] {exc}", file=sys.stderr, flush=True)

    print(f"\n完成 {len(ok)} 个，失败 {len(failed)} 个。输出目录: {out_root}")
    for p, err in failed:
        print(f"  失败: {p} -> {err}", file=sys.stderr)
    return 0 if not failed else 1


def cmd_info(_args: argparse.Namespace) -> int:
    import torch

    print(f"vocalsep {__version__}")
    print(f"python   {sys.version.split()[0]}  ({sys.executable})")
    print(f"torch    {torch.__version__}  cuda可用={torch.cuda.is_available()}")
    print(f"设备选择 {pick_device('auto')}（auto）")
    from demucs.pretrained import get_model  # noqa: F401 仅用于确认包可用

    from .separator import cache_dir, cached_models

    print(f"权重目录 {cache_dir()}")
    cached = cached_models()
    print("已缓存模型: " + (", ".join(sorted(cached)) if cached else "（无，首次运行会自动下载）"))
    return 0


# --------------------------------------------------------------------------- 参数解析


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vocalsep", description="人声分离 + 人声识别")
    p.add_argument("--version", action="version", version=f"vocalsep {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("inputs", nargs="+", help="音频文件或目录")
        sp.add_argument("--model", default="htdemucs", help="demucs 模型名（默认 htdemucs）")
        sp.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="推理设备")
        sp.add_argument("--shifts", type=int, default=1, help="随机移位增强次数（1=快，4=更稳但慢 4 倍）")
        sp.add_argument("--overlap", type=float, default=0.25, help="分段重叠比例 0~1（默认 0.25）")
        sp.add_argument("--jobs", type=int, default=0, help="并行分块数（0=按 CPU 自动）")
        sp.add_argument("-r", "--recursive", action="store_true", help="目录输入时递归子目录")

    sp = sub.add_parser("separate", help="分离出人声/伴奏并写报告")
    common(sp)
    sp.add_argument("-o", "--out", default="", help="输出根目录（默认 ./output）")
    sp.add_argument("--stems", type=int, default=2, choices=[2, 4], help="2=vocals+accompaniment，4=四轨")
    sp.add_argument("--bit-depth", default="16", choices=["16", "24", "32"], help="wav 位深")
    sp.add_argument("--no-stems", action="store_true", help="只出报告，不写 wav")
    sp.add_argument("--no-report", action="store_true", help="不写 report.md/json")
    sp.add_argument("--progress", action="store_true", help="显示 demucs 进度条")
    sp.set_defaults(func=cmd_separate)

    sp = sub.add_parser("detect", help="只判断人声有无与时间轴（不写 wav）")
    common(sp)
    sp.add_argument("--json", default="", help="把结果写到 JSON 文件")
    sp.add_argument("-q", "--quiet", action="store_true", help="不打印汇总表格")
    sp.set_defaults(func=cmd_detect)

    sp = sub.add_parser("split", help="逐句切分 + 按说话人/情绪分文件夹 + 用识别文字命名")
    common(sp)
    sp.add_argument("-o", "--out", default="", help="输出根目录（默认 ./output）")
    sp.add_argument("--no-separate", action="store_true",
                    help="输入已经是纯人声，跳过分离（跑得快）")
    sp.add_argument("--save-vocals", action="store_true", help="顺手保存分离出的 vocals.wav")
    sp.add_argument("--bit-depth", default="16", choices=["16", "24", "32"], help="wav 位深")
    sp.add_argument("--progress", action="store_true", help="显示 demucs 进度条")
    sp.add_argument("--asr", default="auto", choices=["auto", "paraformer", "whisper"],
                    help="识别后端：auto=有 funasr 用 Paraformer（中文推荐），否则 whisper")
    sp.add_argument("--whisper", default="small", help="faster-whisper 模型名（--asr whisper 时用）")
    sp.add_argument("--language", default="auto", help="识别语言（默认 auto；Paraformer 固定 zh）")
    sp.add_argument("--speakers", default="auto", help="auto=自动判断人数，或写死 1/2/3")
    sp.add_argument("--max-speakers", type=int, default=6, help="自动判断人数时的上限")
    sp.add_argument("--no-text", action="store_true", help="不识别文字（文件名用序号）")
    sp.add_argument("--no-speakers", action="store_true", help="不区分说话人（全部放一个文件夹）")
    sp.add_argument("--emotion", action="store_true",
                    help="识别每句情绪，再按 生气/沮丧/平静… 分子目录（speaker_N/<情绪>/文件）")
    sp.add_argument("--gap", type=float, default=0.32, help="停顿超过多少秒算另一句（默认 0.32）")
    sp.add_argument("--min-len", type=float, default=0.6, help="最短句长秒数（默认 0.6）")
    sp.add_argument("--max-len", type=float, default=12.0, help="最长句长秒数（默认 12）")
    sp.add_argument("--clip-sr", default="16000", choices=["16000", "orig"],
                    help="切出来的 wav 采样率：16000 省空间，orig 保持原样")
    sp.set_defaults(func=cmd_split)

    sp = sub.add_parser("info", help="环境与模型缓存")
    sp.set_defaults(func=cmd_info)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
