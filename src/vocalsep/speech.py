"""人声「一句话一句话」切分 + 转文字 + 说话人分组。

流程：
    vocals（44.1k 立体声）
      → 转 16k 单声道
      → 能量 VAD 切句（合并短停顿、拆超长句）
      → 每句转文字（默认 Paraformer 中文 ONNX，可选 faster-whisper）
      → 每句提说话人向量（speechbrain ECAPA），聚类成 speaker_1、speaker_2…
      → 按 `<输出>/<曲名>/speaker_N/NNNN_这句话.wav` 落盘 + segments.json/md
      → 可选情绪识别：再落到 speaker_N/<情绪>/NNNN_这句话.wav

设计约束：
- 重依赖（onnxruntime / faster-whisper / speechbrain / sklearn）全部懒加载：
  只用分离功能时不装也能跑。
- 任何一步失败都要留可读错误，不静默降级：识别失败就写 `未识别.wav` 并把原因记到报告里。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .audio_io import resample as resample_np  # 复用现成的重采样

SR16 = 16000
FRAME = 400  # 25ms @16k
HOP = 160  # 10ms
ILLEGAL = re.compile(r'[\\/:*?"<>|\r\n\t]+')
SPACES = re.compile(r"\s+")


class SpeechError(RuntimeError):
    """切句/转写/聚类过程中的可读错误。"""


# ---------------------------------------------------------------- 配置


@dataclass
class SplitConfig:
    min_len: float = 0.6
    max_len: float = 12.0
    gap: float = 0.32
    pad: float = 0.10
    thr_below_peak: float = 26.0
    floor_db: float = -48.0
    edge_db: float = 6.0
    clip_sr: int | str = 16000  # 16000 或 "orig"（用分离后的原始采样率）
    language: str | None = None
    asr_model: str = "small"
    speakers: str | int = "auto"  # "auto" 或固定人数
    max_speakers: int = 6
    beam_size: int = 5


@dataclass
class Sentence:
    index: int
    start: float
    end: float
    text: str = ""
    language: str = ""
    confidence: float = 0.0
    speaker: int = 0
    embedding: np.ndarray | None = field(default=None, repr=False)
    emotion: str = ""       # 中文情绪名（未做情绪分类时为空）
    emotion_tag: str = ""   # 模型原始标签，如 ANGRY
    path: Path | None = None

    @property
    def duration(self) -> float:
        return max(self.end - self.start, 0.0)


# ---------------------------------------------------------------- 音频工具


def to_16k_mono(wav: np.ndarray, sr: int) -> np.ndarray:
    """[channels, samples] → 16k 单声道 float32。"""
    if wav.ndim == 2:
        mono = wav.mean(axis=0)
    else:
        mono = wav
    mono = np.asarray(mono, dtype=np.float32)
    if sr != SR16:
        mono = _resample(mono, sr, SR16)
    return mono


def _resample(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    """优先用 audio_io 里的 soxr 重采样，不可用时退回线性插值。"""
    try:
        return np.asarray(resample_np(x, sr_from, sr_to), dtype=np.float32)
    except Exception:  # 单声道形状 / soxr 缺失
        n_to = int(round(len(x) * sr_to / sr_from))
        idx = np.linspace(0, len(x) - 1, n_to, dtype=np.float64)
        return np.interp(idx, np.arange(len(x)), x).astype(np.float32)


def _frame_rms_db(mono: np.ndarray, frame: int = FRAME, hop: int = HOP) -> np.ndarray:
    if len(mono) < frame:
        mono = np.pad(mono, (0, frame - len(mono)))
    n = 1 + (len(mono) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    frames = mono[idx]
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    db = 20.0 * np.log10(np.maximum(rms, 1e-8))
    return db


# ---------------------------------------------------------------- 切句


def split_sentences(mono16: np.ndarray, cfg: SplitConfig | None = None) -> list[tuple[float, float]]:
    """能量 VAD 切句，返回 [(start_s, end_s), …]。

    判据用「相对阈值」：以整段 95 分位的帧能量为基准往下压 ``thr_below_peak`` dB，
    这样录音音量小也不会整段漏掉；再叠一个绝对下限 ``floor_db`` 防底噪。
    """
    cfg = cfg or SplitConfig()
    db = _frame_rms_db(mono16)
    if db.size == 0:
        return []

    peak = float(np.percentile(db, 95))
    thr_on = max(peak - cfg.thr_below_peak, cfg.floor_db)
    thr_off = thr_on - cfg.edge_db

    speech = db > thr_on
    # 迟滞：已经开着的帧，掉到 thr_off 以下才算结束
    opened = False
    for i in range(speech.size):
        if not opened and db[i] > thr_on:
            opened = True
        elif opened and db[i] < thr_off:
            opened = False
        speech[i] = opened

    # 帧级 → 时间级
    spans: list[list[float]] = []
    i = 0
    while i < speech.size:
        if not speech[i]:
            i += 1
            continue
        j = i
        while j + 1 < speech.size and speech[j + 1]:
            j += 1
        start = max(i * HOP / SR16 - cfg.pad, 0.0)
        end = min((j * HOP + FRAME) / SR16 + cfg.pad, len(mono16) / SR16)
        if spans and start - spans[-1][1] < cfg.gap:
            spans[-1][1] = end  # 停顿很短，并成一句
        else:
            spans.append([start, end])
        i = j + 1

    # 超长句按最安静的位置拆
    out: list[list[float]] = []
    for start, end in spans:
        while end - start > cfg.max_len:
            lo = int((start + cfg.max_len * 0.5) * SR16 / HOP)
            hi = min(int((start + cfg.max_len) * SR16 / HOP), db.size - 1)
            if hi <= lo:
                break
            cut_frame = lo + int(np.argmin(db[lo:hi]))
            cut = cut_frame * HOP / SR16
            if cut - start < cfg.min_len:
                break
            out.append([start, cut])
            start = cut
        out.append([start, end])

    return [(round(s, 3), round(e, 3)) for s, e in out if e - s >= cfg.min_len]


# ---------------------------------------------------------------- 转文字


def models_root() -> Path:
    """模型放哪：环境变量 > exe 同级 models/ > _internal/models > 仓库 .models/ > 用户目录。"""
    import os
    import sys

    env = os.environ.get("VOCALSEP_MODELS")
    if env:
        return Path(env).expanduser()
    if getattr(sys, "frozen", False):
        base = Path(sys.executable).resolve().parent
        for cand in (base / "models", Path(getattr(sys, "_MEIPASS", base)) / "models", base / "_internal" / "models"):
            if cand.is_dir():
                return cand
        return base / "models"
    root = Path(__file__).resolve().parents[2]
    if (root / "pyproject.toml").exists():
        return root / ".models"
    return Path.home() / ".vocalsep" / "models"


PARAFORMER_REPO = "iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-onnx"
PARAFORMER_FILES = ("model_quant.onnx", "am.mvn", "config.yaml", "tokens.json")


def ensure_paraformer(models_dir: Path, log=None) -> Path:
    """确保中文 Paraformer ONNX 模型在本地；返回模型目录。

    走 modelscope 的直链（国内速度快），不用 modelscope 那个包。
    """
    say = log or (lambda _m: None)
    target = Path(models_dir) / "paraformer"
    if all((target / f).exists() for f in PARAFORMER_FILES):
        return target
    target.mkdir(parents=True, exist_ok=True)
    base = f"https://www.modelscope.cn/models/{PARAFORMER_REPO}/resolve/master"
    for name in PARAFORMER_FILES:
        dst = target / name
        if dst.exists():
            continue
        say(f"下载识别模型 {name} …")
        _download(f"{base}/{name}", dst)
    return target


def _download(url: str, dst: Path) -> None:
    import urllib.request

    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "vocalsep/0.1"})  # hf-mirror 无 UA 会 403
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as fh:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            if total and done * 100 // total % 20 == 0:
                print(f"\r  {dst.name} {done / 1048576:.0f}/{total / 1048576:.0f} MB", end="")
    tmp.replace(dst)


class Transcriber:
    """语音转文字：默认 Paraformer（中文强、快），可切 faster-whisper（多语种）。

    ``backend``: "paraformer" / "whisper"；默认自动——装了 funasr_onnx 用 Paraformer。
    """

    def __init__(
        self,
        backend: str = "auto",
        models_dir: Path | str | None = None,
        whisper_model: str = "small",
        beam_size: int = 5,
    ) -> None:
        self.models_dir = Path(models_dir) if models_dir else Path(".models")
        self.whisper_model = whisper_model
        self.beam_size = beam_size
        self._impl = None
        self._backend = None
        self._requested = backend

    @property
    def backend(self) -> str:
        self._ensure()
        return self._backend

    def _ensure(self) -> None:
        if self._impl is not None:
            return
        if self._requested in ("auto", "paraformer"):
            try:
                from funasr_onnx import Paraformer

                model_dir = ensure_paraformer(self.models_dir)
                self._impl = Paraformer(str(model_dir), batch_size=1, quantize=True)
                self._backend = "paraformer"
                return
            except ImportError:
                if self._requested == "paraformer":
                    raise SpeechError("没装 funasr-onnx：pip install funasr-onnx") from None
            except Exception as exc:
                if self._requested == "paraformer":
                    raise SpeechError(f"Paraformer 加载失败：{type(exc).__name__}: {exc}") from exc
        if self._requested in ("auto", "whisper"):
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise SpeechError(
                    "没有可用的识别后端：装 funasr-onnx（中文推荐）或 faster-whisper"
                ) from exc
            self._impl = WhisperModel(
                self.whisper_model,
                device="cpu",
                compute_type="int8",
                download_root=str(self.models_dir / "whisper"),
                cpu_threads=4,
            )
            self._backend = "whisper"

    def transcribe(self, audio16: np.ndarray, language: str | None = None) -> tuple[str, str, float]:
        self._ensure()
        clip = np.ascontiguousarray(audio16, dtype=np.float32)
        if self._backend == "paraformer":
            result = self._impl(clip)
            text = (result[0].get("preds") or ("", [])) if result else ("", [])
            if isinstance(text, tuple):
                text = text[0]
            return str(text).strip(), "zh", 1.0

        segments, info = self._impl.transcribe(
            clip,
            language=language,
            beam_size=self.beam_size,
            vad_filter=False,
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        text = "".join(seg.text for seg in segments).strip()
        return text, str(info.language or ""), float(info.language_probability or 0.0)


# ---------------------------------------------------------------- 说话人向量


class SpeakerTagger:
    """说话人向量 + 聚类。

    向量后端优先级：modelscope 的 campplus（中文、28MB、onnxruntime）→ speechbrain ECAPA。
    两个都没有时抛错，让调用方显式关掉说话人分组，而不是悄悄把所有句子标成一个人。
    """

    def __init__(self, cache_dir: Path | str | None = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else Path(".models")
        self._run = None

    @property
    def backend(self) -> str:
        self._ensure()
        return "ecapa"

    def _ensure(self) -> None:
        if self._run is not None:
            return
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError as exc:
            raise SpeechError(
                "说话人分组需要 speechbrain：pip install speechbrain"
            ) from exc
        model_dir = ensure_ecapa(self.cache_dir)
        _force_copy_strategy()
        self._run = EncoderClassifier.from_hparams(
            source=str(model_dir), savedir=str(model_dir), run_opts={"device": "cpu"}
        )

    # -- 向量
    def embed(self, audio16: np.ndarray) -> np.ndarray:
        self._ensure()
        import torch

        with torch.no_grad():
            out = self._run.encode_batch(torch.from_numpy(np.ascontiguousarray(audio16)).unsqueeze(0))
        vec = out.squeeze().cpu().numpy().astype(np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec


ECAPA_REPO = "speechbrain/spkrec-ecapa-voxceleb"
ECAPA_FILES = (
    "hyperparams.yaml",
    "embedding_model.ckpt",
    "mean_var_norm_emb.ckpt",
    "classifier.ckpt",
    "label_encoder.txt",
)


def ensure_ecapa(models_dir: Path, log=None) -> Path:
    """确保 ECAPA 说话人模型在本地；返回模型目录。

    不用 speechbrain 自带的下载（它会往 savedir 建符号链接，Windows 没开开发者
    模式直接 WinError 1314），也不用 huggingface_hub 的 API（hf-mirror 会 429），
    而是按文件直链下，缺哪个补哪个。
    """
    import os

    say = log or (lambda _m: None)
    target = Path(models_dir) / "ecapa"
    target.mkdir(parents=True, exist_ok=True)
    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
    base = f"{endpoint}/{ECAPA_REPO}/resolve/main"
    for name in ECAPA_FILES:
        dst = target / name
        if dst.exists() and dst.stat().st_size > 0:
            continue
        say(f"下载说话人模型 {name} …")
        try:
            _download(f"{base}/{name}", dst)
        except Exception as exc:
            raise SpeechError(
                f"说话人模型下载失败（{name}）：{type(exc).__name__}: {exc}。"
                f"可以手动下载后放到 {target}"
            ) from exc
    _point_ecapa_to_local(target)
    return target


def _force_copy_strategy() -> None:
    """让 speechbrain 用复制而不是符号链接加载本地权重。

    它在 Windows 上默认 SYMLINK，没开开发者模式就 WinError 1314。
    """
    try:
        from speechbrain.utils import fetching
        from speechbrain.utils.fetching import LocalStrategy
    except Exception:  # pragma: no cover - 版本差异
        return
    if getattr(fetching, "_vocalsep_copy_patch", False):
        return
    original = fetching.link_with_strategy

    def link_with_strategy(src, dst, local_strategy):  # noqa: ANN001
        if local_strategy == LocalStrategy.SYMLINK:
            local_strategy = LocalStrategy.COPY
        return original(src, dst, local_strategy)

    fetching.link_with_strategy = link_with_strategy
    fetching._vocalsep_copy_patch = True


def _point_ecapa_to_local(model_dir: Path) -> None:
    """把 hyperparams.yaml 里的 pretrained_path 改成本地目录。

    speechbrain 只认本地路径存在与否，写到库名就会去 hub 拉（离线/限流时直接炸）。
    """
    hp = model_dir / "hyperparams.yaml"
    text = hp.read_text(encoding="utf-8")
    want = model_dir.resolve().as_posix()
    lines = []
    for line in text.splitlines():
        if line.startswith("pretrained_path:"):
            line = f"pretrained_path: {want}"
        lines.append(line)
    new = "\n".join(lines) + "\n"
    if new != text:
        hp.write_text(new, encoding="utf-8")


def _kaldi_fbank(audio16: np.ndarray, n_mels: int = 80) -> np.ndarray:
    """和 3D-Speaker campplus 对齐的 80 维 fbank（16k、25ms/10ms、mel 20-8000、log + CMN）。"""
    x = np.asarray(audio16, dtype=np.float32)
    if x.size == 0:
        x = np.zeros(FRAME, dtype=np.float32)
    win, hop = 400, 160
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    frames = x[idx] * np.hamming(win)[None, :]
    spec = np.abs(np.fft.rfft(frames, n=512)) ** 2
    freqs = np.fft.rfftfreq(512, 1.0 / SR16)
    mel = _mel_filterbank(n_mels, 512, SR16, 20.0, 8000.0)
    fb = np.log(np.maximum(spec @ mel.T, 1e-10))
    fb = fb - fb.mean(axis=0, keepdims=True)  # CMN
    return fb.astype(np.float32)


def _mel_filterbank(n_mels: int, n_fft: int, sr: int, low: float, high: float) -> np.ndarray:
    def hz_to_mel(f: np.ndarray | float) -> np.ndarray | float:
        return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)

    def mel_to_hz(m: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mels = np.linspace(hz_to_mel(low), hz_to_mel(high), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center == left:
            center = left + 1
        if right == center:
            right = center + 1
        for k in range(left, center):
            fb[m - 1, k] = (k - left) / (center - left)
        for k in range(center, right):
            fb[m - 1, k] = (right - k) / (right - center)
    return fb


# ---------------------------------------------------------------- 聚类


def cluster_speakers(vectors: list[np.ndarray], max_speakers: int = 6) -> tuple[list[int], dict]:
    """余弦距离层次聚类；人数用轮廓系数挑，挑不出明显结构就认为只有一个人。"""
    n = len(vectors)
    info: dict = {"n_segments": n, "backend": "agglomerative"}
    if n == 0:
        return [], info
    if n == 1:
        return [0], info

    x = np.vstack([v.reshape(1, -1) for v in vectors]).astype(np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.maximum(norms, 1e-8)

    try:
        from sklearn.cluster import AgglomerativeClustering
        from sklearn.metrics import silhouette_score
    except ImportError as exc:  # pragma: no cover
        raise SpeechError("没装 scikit-learn，无法做说话人聚类") from exc

    best_k, best_score, best_labels = 1, -1.0, [0] * n
    # 轮廓系数要求 2 <= k <= n-1，边界要卡住
    upper = min(max_speakers, n - 1)
    for k in range(2, upper + 1):
        labels = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(x)
        if len(set(labels)) < 2:
            continue
        score = float(silhouette_score(x, labels, metric="cosine"))
        if score > best_score:
            best_k, best_score, best_labels = k, score, labels.tolist()

    # 轮廓系数太低说明没有可靠的“两个人”的结构，宁可不分
    if best_score < 0.10:
        info.update(speakers=1, silhouette=round(best_score, 3), k=1)
        return [0] * n, info
    info.update(speakers=best_k, silhouette=round(best_score, 3), k=best_k)
    return best_labels, info


# ---------------------------------------------------------------- 文件命名


def sanitize_filename(text: str, max_len: int = 40) -> str:
    """把识别出来的话变成合法文件名：去标点、空格换下划线、限长。"""
    cleaned = ILLEGAL.sub("", text or "").strip()
    cleaned = SPACES.sub("_", cleaned)
    cleaned = cleaned.strip("._-、，。！？；： ")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("._-")
    return cleaned or "未识别"


# ---------------------------------------------------------------- 主流程


def process_vocals(
    vocals: np.ndarray,
    sr: int,
    out_dir: Path,
    cfg: SplitConfig | None = None,
    transcriber: Transcriber | None = None,
    tagger: SpeakerTagger | None = None,
    emotion_tagger=None,
    log=None,
    on_progress=None,
) -> dict:
    """切句 → 转写 → 说话人分组（可选）→ 情绪分组（可选）→ 落盘，返回报告 dict。

    ``emotion_tagger`` 需提供 ``ensure()`` 和 ``predict(audio16) -> (中文情绪名, 原始标签)``。
    传了就按 ``speaker_N/<情绪>/NNNN_文字.wav`` 落盘；不传则保持原布局。
    """
    cfg = cfg or SplitConfig()
    say = log or (lambda _msg: None)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mono16 = to_16k_mono(vocals, sr)
    spans = split_sentences(mono16, cfg)
    if not spans:
        raise SpeechError("没检测到说话片段（整段几乎是静音或底噪）")
    say(f"切出 {len(spans)} 句，总时长 {sum(e - s for s, e in spans):.1f}s")

    if emotion_tagger is not None:
        say("加载情绪识别模型…")
        emotion_tagger.ensure()

    sentences: list[Sentence] = []
    for i, (start, end) in enumerate(spans, 1):
        clip16 = mono16[int(start * SR16): int(end * SR16)]
        sentences.append(Sentence(index=i, start=start, end=end))

        t0 = time.perf_counter()
        text, lang, prob = "", "", 0.0
        if transcriber is not None:
            text, lang, prob = transcriber.transcribe(clip16, language=cfg.language)
        sentence = sentences[-1]
        sentence.text, sentence.language, sentence.confidence = text, lang, prob

        emo_note = ""
        if emotion_tagger is not None:
            try:
                label, tag = emotion_tagger.predict(clip16)
            except Exception as exc:  # 单句失败不拖垮整批
                label, tag = "未知", ""
                say(f"  [{i}/{len(spans)}] 情绪识别失败：{type(exc).__name__}: {exc}")
            sentence.emotion = label or "未知"
            sentence.emotion_tag = tag or ""
            emo_note = f"  【{sentence.emotion}】"

        if transcriber is not None:
            say(f"  [{i}/{len(spans)}] {start:6.2f}-{end:6.2f}s  {text or '（无文字）'}{emo_note}"
                f"  ({time.perf_counter() - t0:.1f}s)")

        if tagger is not None:
            sentences[-1].embedding = tagger.embed(clip16)
        if on_progress:
            on_progress(i, len(spans))

    cluster_info: dict = {"backend": None}
    if tagger is not None and cfg.speakers != 0:
        vectors = [s.embedding for s in sentences if s.embedding is not None]
        if vectors:
            if isinstance(cfg.speakers, int) and cfg.speakers > 1:
                labels, cluster_info = _fixed_k(vectors, cfg.speakers)
            else:
                labels, cluster_info = cluster_speakers(vectors, cfg.max_speakers)
            for s, label in zip([s for s in sentences if s.embedding is not None], labels):
                s.speaker = int(label) + 1
            cluster_info["backend"] = tagger.backend
            say(f"说话人：{cluster_info.get('speakers', 1)} 人（轮廓系数 {cluster_info.get('silhouette', '-')}）")

    # 落盘：speaker_N/<情绪>/NNNN_文字.wav（没开情绪时还是 speaker_N/NNNN_文字.wav）
    target_sr = sr if cfg.clip_sr == "orig" else int(cfg.clip_sr)
    for s in sentences:
        speaker_dir = out_dir / f"speaker_{s.speaker}"
        target_dir = speaker_dir / (s.emotion or "未知") if emotion_tagger is not None else speaker_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        name = f"{s.index:04d}_{sanitize_filename(s.text)}.wav"
        path = target_dir / name
        clip = _slice(vocals, sr, s.start, s.end)
        if target_sr != sr:
            clip = _resample(clip, sr, target_sr)
        _write_mono_wav(path, clip, target_sr)
        s.path = path
        s.embedding = None

    emotion_count: dict[str, int] = {}
    for s in sentences:
        if s.emotion:
            emotion_count[s.emotion] = emotion_count.get(s.emotion, 0) + 1

    report = {
        "source_sr": sr,
        "clip_sr": target_sr,
        "emotion_enabled": emotion_tagger is not None,
        "emotion_count": emotion_count,
        "sentences": [
            {
                "index": s.index,
                "start": s.start,
                "end": s.end,
                "duration": round(s.duration, 3),
                "speaker": s.speaker,
                "emotion": s.emotion,
                "emotion_tag": s.emotion_tag,
                "text": s.text,
                "language": s.language,
                "confidence": round(s.confidence, 3),
                "file": str(s.path.relative_to(out_dir)) if s.path else None,
            }
            for s in sentences
        ],
        "speaker_count": len({s.speaker for s in sentences}),
        "cluster": cluster_info,
        "config": {
            "min_len": cfg.min_len, "max_len": cfg.max_len, "gap": cfg.gap,
            "asr_model": cfg.asr_model, "language": cfg.language,
            "emotion": emotion_tagger is not None,
        },
    }
    (out_dir / "segments.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "segments.md").write_text(render_segments_md(report), encoding="utf-8")
    return report


def _fixed_k(vectors: list[np.ndarray], k: int) -> tuple[list[int], dict]:
    from sklearn.cluster import AgglomerativeClustering

    x = np.vstack([v.reshape(1, -1) for v in vectors]).astype(np.float64)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    labels = AgglomerativeClustering(n_clusters=min(k, len(vectors)), metric="cosine", linkage="average").fit_predict(x)
    return labels.tolist(), {"speakers": len(set(labels.tolist())), "k": k, "silhouette": None}


def _slice(vocals: np.ndarray, sr: int, start: float, end: float) -> np.ndarray:
    a = max(int(start * sr), 0)
    b = min(int(end * sr), vocals.shape[-1])
    clip = vocals[:, a:b]
    if clip.ndim == 2:
        clip = clip.mean(axis=0)
    return np.asarray(clip, dtype=np.float32)


def _write_mono_wav(path: Path, mono: np.ndarray, sr: int) -> None:
    import soundfile as sf

    sf.write(str(path), np.clip(mono, -1.0, 1.0), sr, subtype="PCM_16")


def render_segments_md(report: dict) -> str:
    rows = report["sentences"]
    lines = [
        f"# 分句结果（{report['speaker_count']} 个说话人，{len(rows)} 句）",
        "",
        "| # | 起 | 止 | 说话人 | 情绪 | 文字 | 文件 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        text = (r["text"] or "（未识别）").replace("|", "／")
        emotion = r.get("emotion") or "—"
        lines.append(
            f"| {r['index']} | {r['start']:.2f}s | {r['end']:.2f}s | speaker_{r['speaker']} "
            f"| {emotion} | {text} | {r['file']} |"
        )
    return "\n".join(lines) + "\n"
