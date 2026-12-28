"""VocalSep 图形界面（深色科技风，纯 tkinter 绘制，零额外依赖）。

设计要点：
- 不用 ttk 原生控件做主视觉，全部用 Canvas 自绘（圆角按钮、分段进度条、开关、状态灯），
  这样打包出来的 exe 在任何 Windows 上都是同一个样子，不会退化成灰突突的默认主题。
- 分离在后台线程跑，UI 线程只通过 queue 取消息，避免界面卡死。
- 任何异常都要显示到日志区，不静默吞掉。
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .audio_io import load_audio, write_wav
from .cli import expand_inputs, render_report_md, unique_dir
from .separator import MODEL_SR, StemSeparator
from .vad import VadConfig, detect_vocal_activity

AUDIO_TYPES = [
    ("音频文件", "*.wav *.mp3 *.flac *.ogg *.m4a *.aac *.wma *.aiff *.opus"),
    ("全部文件", "*.*"),
]

# ---------------------------------------------------------------- 配色 / 字体

BG = "#050a11"
PANEL = "#0a1521"
PANEL_HI = "#0e1e2e"
FIELD = "#071019"
BORDER = "#12303f"
BORDER_HI = "#1d5a72"
ACCENT = "#22d3ee"
ACCENT_SOFT = "#67e8f9"
ACCENT_DEEP = "#0e7490"
TEXT = "#d7e8f6"
TEXT_DIM = "#6d8ba5"
TEXT_MUTE = "#3f5b70"
OK = "#34d399"
WARN = "#fbbf24"
ERR = "#f87171"

MONO = "Consolas"
SANS = "Microsoft YaHei UI"


def f_mono(size: int, bold: bool = False) -> tuple:
    return (MONO, size, "bold" if bold else "normal")


def f_ui(size: int, bold: bool = False) -> tuple:
    return (SANS, size, "bold" if bold else "normal")


def _round_pts(x1: float, y1: float, x2: float, y2: float, r: float) -> list[float]:
    """圆角矩形的顶点序列（配合 smooth=True 使用）。"""
    return [
        x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
        x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
        x1, y2, x1, y2 - r, x1, y1 + r, x1, y1,
    ]


# ---------------------------------------------------------------- 自绘控件


class GlowButton(tk.Canvas):
    """圆角按钮：主按钮是亮青色，次级是描边幽灵按钮。"""

    def __init__(
        self,
        master,
        text: str,
        command=None,
        width: int = 150,
        height: int = 38,
        variant: str = "primary",
        parent_bg: str = PANEL,
    ) -> None:
        super().__init__(
            master, width=width, height=height, bg=parent_bg,
            highlightthickness=0, bd=0, cursor="hand2",
        )
        self._text = text
        self._command = command
        self._variant = variant
        self._enabled = True
        self._hover = False
        self._press = False
        self._bw = width
        self._bh = height
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<ButtonRelease-1>", self._on_release)
        self._redraw()

    # -- 状态
    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        self.configure(cursor="hand2" if enabled else "arrow")
        self._redraw()

    def set_text(self, text: str) -> None:
        self._text = text
        self._redraw()

    # -- 事件
    def _on_enter(self, _event) -> None:
        if self._enabled:
            self._hover = True
            self._redraw()

    def _on_leave(self, _event) -> None:
        self._hover = False
        self._press = False
        self._redraw()

    def _on_press(self, _event) -> None:
        if self._enabled:
            self._press = True
            self._redraw()

    def _on_release(self, event) -> None:
        if not self._enabled:
            return
        was = self._press
        self._press = False
        self._redraw()
        if was and 0 <= event.x <= self._bw and 0 <= event.y <= self._bh and self._command:
            self._command()

    # -- 绘制
    def _redraw(self) -> None:
        self.delete("all")
        primary = self._variant == "primary"
        if not self._enabled:
            fill, outline, fg = PANEL_HI, BORDER, TEXT_MUTE
        elif primary:
            fill = ACCENT_SOFT if self._hover else ACCENT
            if self._press:
                fill = "#a5f3fc"
            outline, fg = fill, "#04141b"
        else:
            fill = PANEL_HI if self._hover else PANEL
            outline = ACCENT if self._hover else BORDER_HI
            fg = ACCENT_SOFT if self._hover else TEXT

        pts = _round_pts(1, 1, self._bw - 1, self._bh - 1, 7)
        self.create_polygon(pts, smooth=True, fill=fill, outline=outline, width=1)
        if primary and self._enabled:
            # 顶部高光，别太亮，免得像塑料
            self.create_line(9, 2, self._bw - 9, 2, fill="#e6feff" if self._hover else "#8ef2ff")
        self.create_text(
            self._bw / 2, self._bh / 2 + 1,
            text=self._text, fill=fg, font=f_ui(10, bold=True),
        )


class SegmentedBar(tk.Canvas):
    """分段式进度条：空跑时中间有一条来回扫的光带。"""

    def __init__(self, master, segments: int = 48, height: int = 12, parent_bg: str = PANEL) -> None:
        self._segments = segments
        self._height = height
        super().__init__(master, height=height, bg=parent_bg, highlightthickness=0, bd=0)
        self._frac = 0.0
        self._sweep: int | None = None
        self._sweep_pos = 0
        self._sweep_job: str | None = None
        self.bind("<Configure>", lambda _e: self._redraw())
        self._redraw()

    def set_fraction(self, frac: float) -> None:
        self._frac = max(0.0, min(1.0, frac))
        self._redraw()

    def start_sweep(self) -> None:
        if self._sweep_job is None:
            self._sweep = 0
            self._tick_sweep()

    def stop_sweep(self) -> None:
        if self._sweep_job is not None:
            self.after_cancel(self._sweep_job)
            self._sweep_job = None
        self._sweep = None
        self._redraw()

    def _tick_sweep(self) -> None:
        self._sweep_pos = (self._sweep_pos + 1) % (self._segments + 8)
        self._redraw()
        self._sweep_job = self.after(70, self._tick_sweep)

    def _redraw(self) -> None:
        self.delete("all")
        width = max(self.winfo_width(), 40)
        gap = 2
        seg_w = max((width - gap * (self._segments - 1)) / self._segments, 1.5)
        filled = self._frac * self._segments
        for i in range(self._segments):
            x1 = i * (seg_w + gap)
            x2 = x1 + seg_w
            if i < int(filled):
                color = ACCENT
            elif i < filled:
                color = ACCENT_SOFT
            else:
                color = "#10222f"
            if self._sweep is not None:
                dist = abs(i - self._sweep_pos)
                if dist == 0:
                    color = "#e6feff"
                elif dist <= 3 and i >= filled:
                    color = "#1b4b5e" if dist > 1 else "#2b6a7f"
            self.create_rectangle(x1, 2, x2, self._height - 2, fill=color, outline="")


class Toggle(tk.Canvas):
    """开关（40x20 胶囊），比 ttk.Checkbutton 干净。"""

    def __init__(self, master, variable: tk.BooleanVar, parent_bg: str = PANEL) -> None:
        super().__init__(master, width=40, height=20, bg=parent_bg, highlightthickness=0, bd=0, cursor="hand2")
        self._var = variable
        self._var.trace_add("write", lambda *_: self._redraw())
        self.bind("<Button-1>", lambda _e: self._var.set(not self._var.get()))
        self._redraw()

    def _redraw(self) -> None:
        self.delete("all")
        on = bool(self._var.get())
        track = ACCENT_DEEP if on else "#16303f"
        pts = _round_pts(1, 1, 39, 19, 9)
        self.create_polygon(pts, smooth=True, fill=track, outline=ACCENT if on else BORDER_HI, width=1)
        cx = 30 if on else 10
        self.create_oval(cx - 6, 4, cx + 6, 16, fill=ACCENT_SOFT if on else "#4d6b80", outline="")


class StatusPill(tk.Canvas):
    """右上角状态：呼吸灯 + 文案。"""

    def __init__(self, master, parent_bg: str = BG, width: int = 150, height: int = 30) -> None:
        super().__init__(master, width=width, height=height, bg=parent_bg, highlightthickness=0, bd=0)
        self._label = "就绪"
        self._color = OK
        self._phase = 0.0
        self._grow = True
        self._redraw()
        self.after(90, self._breathe)

    def set(self, label: str, color: str) -> None:
        self._label = label
        self._color = color
        self._redraw()

    def _breathe(self) -> None:
        step = 0.06
        if self._grow:
            self._phase += step
            if self._phase >= 1.0:
                self._phase, self._grow = 1.0, False
        else:
            self._phase -= step
            if self._phase <= 0.2:
                self._phase, self._grow = 0.2, True
        self._redraw()
        self.after(90, self._breathe)

    def _redraw(self) -> None:
        self.delete("all")
        w = int(self.winfo_reqwidth())
        pts = _round_pts(1, 1, w - 1, 29, 14)
        self.create_polygon(pts, smooth=True, fill="#0a1a24", outline=BORDER_HI, width=1)
        cx, cy = 18, 15
        radius = 3.2 + 2.2 * self._phase
        self.create_oval(cx - radius - 3, cy - radius - 3, cx + radius + 3, cy + radius + 3,
                         outline="", fill=self._dim(self._color))
        self.create_oval(cx - 3, cy - 3, cx + 3, cy + 3, outline="", fill=self._color)
        self.create_text(cx + 14, cy + 1, text=self._label, anchor="w", fill=TEXT, font=f_ui(9))

    @staticmethod
    def _dim(color: str) -> str:
        """把颜色往底色上压暗，用来做光晕。"""
        r = int(color[1:3], 16)
        g = int(color[3:5], 16)
        b = int(color[5:7], 16)
        mix = lambda c: int(c * 0.28)  # noqa: E731
        return f"#{mix(r):02x}{mix(g):02x}{mix(b):02x}"


# ---------------------------------------------------------------- 主界面


class App:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.msgs: queue.Queue[tuple[str, object]] = queue.Queue()
        self.worker: threading.Thread | None = None
        self.separator: StemSeparator | None = None
        self.last_out: Path | None = None
        self._started_at = 0.0
        self._transcriber = None  # 分句模式才创建（识别模型加载一次后复用）
        self._tagger = None
        self._emotion = None

        root.title("VocalSep — 人声分离 / 逐句切分 / 说话人分组 / 情绪分类")
        root.configure(bg=BG)
        root.geometry("1080x780")
        root.minsize(1000, 720)
        self._dark_titlebar()

        outer = tk.Frame(root, bg=BG)
        outer.pack(fill="both", expand=True)

        self._build_header(outer)
        body = tk.Frame(outer, bg=BG)
        body.pack(fill="both", expand=True, padx=22, pady=(4, 18))
        body.columnconfigure(0, weight=1)

        self._build_input_card(body, row=0)
        self._build_output_card(body, row=1)
        self._build_action_row(body, row=2)
        self._build_progress(body, row=3)
        self._build_log_card(body, row=4)
        body.rowconfigure(4, weight=1)

        self.root.after(100, self.drain)
        self.say("系统就绪：选择音频文件或文件夹，然后按「开始处理」。", tag="dim")
        self.say("首次处理需要加载模型（约 5~15 秒），之后同一模型会复用。", tag="dim")

    # ------------------------------------------------------------ 外观细节

    def _dark_titlebar(self) -> None:
        """让 Windows 标题栏也变深色。

        必须在窗口真正映射之后再调（太早拿到的是 0 号句柄，DWM 静默失败，
        标题栏就一直是白的，和深色界面接在一起很难看）。
        """
        try:
            import ctypes

            self.root.update_idletasks()
            self.root.update()
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
            if not hwnd:
                hwnd = self.root.winfo_id()
            value = ctypes.c_int(1)
            last = None
            for attr in (20, 19):  # DWMWA_USE_IMMERSIVE_DARK_MODE: 20 新系统 / 19 旧系统
                last = ctypes.windll.dwmapi.DwmSetWindowAttribute(
                    hwnd, attr, ctypes.byref(value), ctypes.sizeof(value)
                )
                if last == 0:
                    return
            print(f"[gui] 深色标题栏设置失败 hwnd={hwnd} hr={last}", file=__import__("sys").stderr)
        except Exception as exc:  # 非 Windows / 老系统：保持系统默认标题栏
            print(f"[gui] 深色标题栏不可用: {exc}", file=__import__("sys").stderr)

    def _build_header(self, parent: tk.Frame) -> None:
        header = tk.Frame(parent, bg=BG, height=92)
        header.pack(fill="x")
        header.pack_propagate(False)

        left = tk.Frame(header, bg=BG)
        left.pack(side="left", padx=(24, 0), pady=(16, 10))
        self.logo = tk.Canvas(left, width=330, height=42, bg=BG, highlightthickness=0, bd=0)
        self.logo.pack(anchor="w")
        self.logo.create_text(
            2, 22, anchor="w", text="V O C A L S E P", fill=ACCENT,
            font=(MONO, 20, "bold"),
        )
        self.logo.create_text(
            3, 2, anchor="w", text="AUDIO  STEM  SEPARATION", fill=TEXT_MUTE, font=f_mono(8),
        )
        tk.Label(
            left, text="人声分离 · 人声检测 · 纯本地运行", bg=BG, fg=TEXT_DIM, font=f_ui(9),
        ).pack(anchor="w")

        right = tk.Frame(header, bg=BG)
        right.pack(side="right", padx=(0, 24), pady=(22, 10))
        self.pill = StatusPill(right)
        self.pill.pack(anchor="e")
        self.hint = tk.Label(
            right, text="", bg=BG, fg=TEXT_MUTE, font=f_mono(8),
        )
        self.hint.pack(anchor="e", pady=(6, 0))

        # 分隔线：青色渐隐
        sep = tk.Canvas(header, height=2, bg=BG, highlightthickness=0, bd=0)
        sep.pack(side="bottom", fill="x", padx=22)
        sep.bind("<Configure>", lambda e, c=sep: self._draw_separator(c, e.width))

    @staticmethod
    def _draw_separator(canvas: tk.Canvas, width: int) -> None:
        canvas.delete("all")
        if width <= 1:
            return
        steps = max(width // 4, 1)
        for i in range(steps):
            x = i * width / steps
            t = i / steps
            # 左侧亮，向右淡出
            alpha = max(0.0, 1.0 - t * 1.15)
            r = int(0x09 + (0x22 - 0x09) * alpha)
            g = int(0x1a + (0xd3 - 0x1a) * alpha)
            b = int(0x26 + (0xee - 0x26) * alpha)
            canvas.create_line(x, 1, x + width / steps, 1, fill=f"#{r:02x}{g:02x}{b:02x}")

    def _card(self, parent: tk.Frame, title: str, row: int, subtitle: str = "") -> tk.Frame:
        wrap = tk.Frame(parent, bg=BG)
        wrap.grid(row=row, column=0, sticky="ew", pady=(10, 0))
        frame = tk.Frame(wrap, bg=PANEL, highlightthickness=1,
                         highlightbackground=BORDER, highlightcolor=BORDER)
        frame.pack(fill="x")
        # 卡片左侧一条青色竖条，是整个界面的“科技感”锚点
        tk.Frame(frame, bg=ACCENT_DEEP, width=3).pack(side="left", fill="y")
        col = tk.Frame(frame, bg=PANEL)
        col.pack(side="left", fill="both", expand=True)
        head = tk.Frame(col, bg=PANEL)
        head.pack(fill="x", padx=14, pady=(10, 0))
        tk.Label(head, text="▍", bg=PANEL, fg=ACCENT, font=f_ui(10, bold=True)).pack(side="left")
        tk.Label(head, text=title, bg=PANEL, fg=TEXT, font=f_ui(10, bold=True)).pack(side="left", padx=(2, 0))
        if subtitle:
            tk.Label(head, text=subtitle, bg=PANEL, fg=TEXT_MUTE, font=f_mono(8)).pack(side="left", padx=(10, 0))
        inner = tk.Frame(col, bg=PANEL)
        inner.pack(fill="both", expand=True, padx=14, pady=(8, 12))
        return inner

    def _field(self, parent: tk.Frame, textvariable: tk.StringVar) -> tk.Entry:
        entry = tk.Entry(
            parent, textvariable=textvariable, bg=FIELD, fg=TEXT,
            insertbackground=ACCENT, relief="flat", font=f_mono(10),
            highlightthickness=1, highlightbackground=BORDER, highlightcolor=ACCENT,
        )
        return entry

    # ------------------------------------------------------------ 卡片

    def _build_input_card(self, parent: tk.Frame, row: int) -> None:
        inner = self._card(parent, "输入", row, "INPUT SOURCE")
        inner.columnconfigure(0, weight=1)
        self.input_var = tk.StringVar()
        entry = self._field(inner, self.input_var)
        entry.grid(row=0, column=0, sticky="ew", ipady=6)
        GlowButton(inner, "选择文件", self.pick_files, width=104, height=34, variant="ghost",
                   parent_bg=PANEL).grid(row=0, column=1, padx=(10, 0))
        GlowButton(inner, "选择文件夹", self.pick_dir, width=104, height=34, variant="ghost",
                   parent_bg=PANEL).grid(row=0, column=2, padx=(8, 0))
        tk.Label(inner, text="多个文件用 ; 分隔；选文件夹会按扩展名筛选音频", bg=PANEL,
                 fg=TEXT_MUTE, font=f_ui(8)).grid(row=1, column=0, sticky="w", pady=(6, 0))

    def _build_output_card(self, parent: tk.Frame, row: int) -> None:
        inner = self._card(parent, "输出与参数", row, "OUTPUT / PARAMETERS")
        inner.columnconfigure(0, weight=1)

        self.out_var = tk.StringVar(value=str(Path.cwd() / "output"))
        entry = self._field(inner, self.out_var)
        entry.grid(row=0, column=0, sticky="ew", ipady=6)
        GlowButton(inner, "浏览", self.pick_out, width=76, height=34, variant="ghost",
                   parent_bg=PANEL).grid(row=0, column=1, padx=(10, 0))
        GlowButton(inner, "打开目录", self.open_out, width=104, height=34, variant="ghost",
                   parent_bg=PANEL).grid(row=0, column=2, padx=(8, 0))

        opts = tk.Frame(inner, bg=PANEL)
        opts.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(14, 0))

        self._style_combobox()
        self.model_var = tk.StringVar(value="htdemucs")
        self.stems_var = tk.StringVar(value="人声 + 伴奏")
        self.depth_var = tk.StringVar(value="16")
        self.recursive_var = tk.BooleanVar(value=True)

        self._option(opts, "模型", ["htdemucs", "htdemucs_ft"], self.model_var, width=13)
        self._option(opts, "输出", ["人声 + 伴奏", "四轨（鼓/贝斯/其他/人声）"], self.stems_var, width=24)
        self._option(opts, "位深", ["16", "24", "32"], self.depth_var, width=4)

        tail = tk.Frame(opts, bg=PANEL)
        tail.pack(side="left", padx=(0, 0))
        tk.Label(tail, text="递归子目录", bg=PANEL, fg=TEXT_DIM, font=f_ui(9)).pack(side="left", padx=(0, 8))
        Toggle(tail, self.recursive_var, parent_bg=PANEL).pack(side="left")

        # 第二行：分句提取（识别文字当文件名 + 按说话人分文件夹）
        opts2 = tk.Frame(inner, bg=PANEL)
        opts2.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(10, 0))
        self.split_var = tk.BooleanVar(value=False)
        self.speakers_var = tk.StringVar(value="自动判断")
        Toggle(opts2, self.split_var, parent_bg=PANEL).pack(side="left")
        tk.Label(opts2, text="分句提取（每句一个 wav，用识别出的文字当文件名）",
                 bg=PANEL, fg=TEXT, font=f_ui(9)).pack(side="left", padx=(8, 18))
        self._option(opts2, "说话人", ["自动判断", "1 人", "2 人", "3 人", "4 人"],
                     self.speakers_var, width=10)
        tk.Label(opts2, text="不同说话人分到 speaker_1、speaker_2 … 子目录",
                 bg=PANEL, fg=TEXT_MUTE, font=f_ui(8)).pack(side="left")

        # 第三行：情绪分类（在 speaker_N 下再按情绪分子目录）
        opts3 = tk.Frame(inner, bg=PANEL)
        opts3.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(10, 0))
        self.emotion_var = tk.BooleanVar(value=False)
        Toggle(opts3, self.emotion_var, parent_bg=PANEL).pack(side="left")
        tk.Label(opts3, text="情绪分类（每句再按 生气 / 沮丧 / 平静 … 分子目录）",
                 bg=PANEL, fg=TEXT, font=f_ui(9)).pack(side="left", padx=(8, 18))
        tk.Label(opts3, text="路径：speaker_1 / 生气 / 0001_文字.wav",
                 bg=PANEL, fg=TEXT_MUTE, font=f_ui(8)).pack(side="left")

    def _style_combobox(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "SciFi.TCombobox",
            fieldbackground=FIELD, background=PANEL_HI, foreground=TEXT,
            arrowcolor=ACCENT, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER,
            selectbackground=FIELD, selectforeground=ACCENT, padding=4,
        )
        style.map(
            "SciFi.TCombobox",
            fieldbackground=[("readonly", FIELD)],
            foreground=[("readonly", TEXT)],
            bordercolor=[("focus", ACCENT)],
        )
        self.root.option_add("*TCombobox*Listbox.background", PANEL_HI)
        self.root.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.root.option_add("*TCombobox*Listbox.selectBackground", ACCENT_DEEP)
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#eafeff")
        self.root.option_add("*TCombobox*Listbox.font", f_mono(10))

        # 日志区滚动条也换成深色窄条，不然默认灰条很跳
        style.configure(
            "SciFi.Vertical.TScrollbar",
            background=PANEL_HI, troughcolor="#04080d", bordercolor=BG,
            arrowcolor=ACCENT_DEEP, darkcolor=PANEL_HI, lightcolor=PANEL_HI,
            width=9, arrowsize=9, relief="flat",
        )
        style.map(
            "SciFi.Vertical.TScrollbar",
            background=[("active", ACCENT_DEEP), ("pressed", ACCENT)],
        )

    def _option(self, parent: tk.Frame, label: str, values: list[str], var: tk.StringVar, width: int) -> None:
        tk.Label(parent, text=label, bg=PANEL, fg=TEXT_DIM, font=f_ui(9)).pack(side="left", padx=(0, 6))
        box = ttk.Combobox(
            parent, textvariable=var, values=values, width=width,
            state="readonly", style="SciFi.TCombobox", font=f_mono(9),
        )
        box.pack(side="left", padx=(0, 18))

    def _build_action_row(self, parent: tk.Frame, row: int) -> None:
        bar = tk.Frame(parent, bg=BG)
        bar.grid(row=row, column=0, sticky="ew", pady=(14, 0))
        self.run_btn = GlowButton(bar, "▶   开始处理", self.start, width=176, height=44,
                                  variant="primary", parent_bg=BG)
        self.run_btn.pack(side="left")
        self.clear_btn = GlowButton(bar, "清空日志", self.clear_log, width=104, height=44,
                                    variant="ghost", parent_bg=BG)
        self.clear_btn.pack(side="left", padx=(10, 0))

        self.status = tk.Label(bar, text="空闲", bg=BG, fg=TEXT_DIM, font=f_ui(9))
        self.status.pack(side="left", padx=(16, 0))

        self.elapsed = tk.Label(bar, text="", bg=BG, fg=TEXT_MUTE, font=f_mono(9))
        self.elapsed.pack(side="right")

    def _build_progress(self, parent: tk.Frame, row: int) -> None:
        wrap = tk.Frame(parent, bg=BG)
        wrap.grid(row=row, column=0, sticky="ew", pady=(12, 0))
        self.bar = SegmentedBar(wrap, segments=52, height=12, parent_bg=BG)
        self.bar.pack(fill="x")
        self.percent = tk.Label(wrap, text="0%", bg=BG, fg=TEXT_MUTE, font=f_mono(8))
        self.percent.pack(anchor="e", pady=(4, 0))

    def _build_log_card(self, parent: tk.Frame, row: int) -> None:
        inner = self._card(parent, "运行日志", row, "CONSOLE")
        inner.columnconfigure(0, weight=1)
        inner.rowconfigure(0, weight=1)

        self.log = tk.Text(
            inner, height=12, wrap="word", bg="#04080d", fg="#9fc3da",
            insertbackground=ACCENT, relief="flat", font=f_mono(9),
            padx=12, pady=8, spacing1=1, spacing3=2, state="disabled",
            highlightthickness=1, highlightbackground=BORDER, selectbackground=ACCENT_DEEP,
        )
        self.log.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(inner, orient="vertical", command=self.log.yview,
                           style="SciFi.Vertical.TScrollbar")
        sb.grid(row=0, column=1, sticky="ns", padx=(6, 0))
        self.log.configure(yscrollcommand=sb.set)

        self.log.tag_configure("dim", foreground=TEXT_MUTE)
        self.log.tag_configure("time", foreground="#2f6b82")
        self.log.tag_configure("ok", foreground=OK)
        self.log.tag_configure("warn", foreground=WARN)
        self.log.tag_configure("err", foreground=ERR)
        self.log.tag_configure("head", foreground=ACCENT, font=f_mono(9, bold=True))
        self.log.tag_configure("cyan", foreground=ACCENT_SOFT)
        self.log.bind("<MouseWheel>", self._scroll_log)

    def _scroll_log(self, event) -> str:
        self.log.yview_scroll(-1 * int(event.delta / 120), "units")
        return "break"

    # ------------------------------------------------------------ 日志

    def say(self, text: str, tag: str = "") -> None:
        self.log.configure(state="normal")
        stamp = time.strftime("%H:%M:%S")
        self.log.insert("end", f"{stamp}  ", ("time",))
        line = text.rstrip()
        if tag:
            self.log.insert("end", line + "\n", (tag,))
        else:
            self.log.insert("end", line + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def clear_log(self) -> None:
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")

    # ------------------------------------------------------------ 选择

    def pick_files(self) -> None:
        paths = filedialog.askopenfilenames(title="选择音频", filetypes=AUDIO_TYPES)
        if paths:
            self.input_var.set(";".join(paths))

    def pick_dir(self) -> None:
        d = filedialog.askdirectory(title="选择文件夹")
        if d:
            self.input_var.set(d)

    def pick_out(self) -> None:
        d = filedialog.askdirectory(title="选择输出目录")
        if d:
            self.out_var.set(d)

    def open_out(self) -> None:
        target = self.last_out or Path(self.out_var.get())
        if target.exists():
            import os

            os.startfile(str(target))  # noqa: S606 - 打开资源管理器
        else:
            messagebox.showinfo("还没输出", f"目录不存在：{target}")

    # ------------------------------------------------------------ 主流程

    def start(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        raw = self.input_var.get().strip()
        if not raw:
            messagebox.showwarning("缺少输入", "先选一个音频文件或文件夹")
            return

        inputs = [p.strip() for p in raw.split(";") if p.strip()]
        files = expand_inputs(inputs, recursive=self.recursive_var.get())
        if not files:
            messagebox.showerror("没有音频", "输入里没找到可处理的音频文件（wav/mp3/flac/ogg/m4a…）")
            return
        if self.emotion_var.get() and not self.split_var.get():
            messagebox.showwarning("需要分句", "情绪分类要先打开「分句提取」")
            return

        self.run_btn.set_enabled(False)
        self.run_btn.set_text("处理中…")
        self.pill.set("运行中", ACCENT)
        self.status.configure(text=f"0 / {len(files)}", fg=ACCENT)
        self.bar.set_fraction(0.0)
        self.bar.start_sweep()
        self.percent.configure(text="0%")
        self._started_at = time.perf_counter()
        self._tick_elapsed()
        self.say(f"开始处理 {len(files)} 个文件", tag="head")

        two_stems = self.stems_var.get().startswith("人声")
        do_split = bool(self.split_var.get())
        do_emotion = bool(self.emotion_var.get()) and do_split
        speakers = self.speakers_var.get()
        speakers_arg: str | int = "auto" if speakers.startswith("自动") else int(speakers.split()[0])
        self.worker = threading.Thread(
            target=self.work,
            args=(files, two_stems, self.depth_var.get(), self.model_var.get(),
                  do_split, speakers_arg, do_emotion),
            daemon=True,
        )
        self.worker.start()

    def _tick_elapsed(self) -> None:
        if self.worker and self.worker.is_alive():
            spent = time.perf_counter() - self._started_at
            self.elapsed.configure(text=f"ELAPSED {spent:5.1f}s")
            self.root.after(200, self._tick_elapsed)

    def work(
        self,
        files: list[Path],
        two_stems: bool,
        depth: str,
        model: str,
        do_split: bool = False,
        speakers: str | int = "auto",
        do_emotion: bool = False,
    ) -> None:
        out_root = Path(self.out_var.get())
        try:
            if self.separator is None or self.separator.model_name != model:
                self.msgs.put(("log", f"加载模型 {model} …"))
                self.separator = StemSeparator(model_name=model, device="auto", progress=False)
                self.msgs.put(("log", f"模型就绪，设备 {self.separator.device}"))
                self.msgs.put(("hint", f"{self.separator.device.upper()} · {model}"))
            sep = self.separator

            if do_split:
                extra = " + 情绪" if do_emotion else ""
                self.msgs.put(("log", f"准备识别模型（首次会下载中文识别 + 说话人{extra}模型，约 {530 if do_emotion else 320}MB）…"))

            for i, path in enumerate(files, 1):
                self.msgs.put(("status", f"处理 {i}/{len(files)}"))
                self.msgs.put(("log", f"[{i}/{len(files)}] {path.name}"))
                try:
                    report = self.one(path, sep, two_stems, depth, out_root, do_split, speakers,
                                      i, len(files), do_emotion)
                except Exception as exc:
                    self.msgs.put(("log", f"✗ 失败：{type(exc).__name__}: {exc}"))
                    self.msgs.put(("log", traceback.format_exc(limit=3)))
                    self.msgs.put(("progress", i / len(files)))
                    continue
                v = report["vocal"]
                self.msgs.put((
                    "log",
                    f"✓ 人声{'有' if v['has_vocal'] else '无'}｜占比 {v['vocal_ratio']*100:.1f}%"
                    f"｜{len(v['segments'])} 段｜耗时 {report['elapsed_seconds']}s"
                    f"｜{report['speed_vs_realtime']}x 实时",
                ))
                split = report.get("split")
                if split:
                    self.msgs.put((
                        "log",
                        f"  分句：{len(split['sentences'])} 句 → {split['speaker_count']} 个说话人"
                        f"，在 {Path(self.out_var.get()) / path.stem / 'sentences'}",
                    ))
                self.last_out = out_root
                self.msgs.put(("progress", i / len(files)))
            self.msgs.put(("done", len(files)))
        except Exception as exc:
            self.msgs.put(("log", f"任务失败：{type(exc).__name__}: {exc}"))
            self.msgs.put(("log", traceback.format_exc(limit=4)))
            self.msgs.put(("done", 0))

    def one(
        self,
        path: Path,
        sep: StemSeparator,
        two_stems: bool,
        depth: str,
        out_root: Path,
        do_split: bool = False,
        speakers: str | int = "auto",
        file_index: int = 1,
        file_total: int = 1,
        do_emotion: bool = False,
    ) -> dict:
        import json

        t0 = time.perf_counter()
        wav, sr = load_audio(str(path), target_sr=MODEL_SR)
        self.msgs.put(("log", f"读取完成：{wav.shape[1] / sr:.1f}s / {wav.shape[0]}ch @ {sr}Hz"))
        stems = sep.separate(wav, sr)
        act = detect_vocal_activity(stems["vocals"], sr, VadConfig())
        elapsed = time.perf_counter() - t0

        out_dir = unique_dir(out_root, path.stem)
        out_dir.mkdir(parents=True, exist_ok=True)

        if two_stems:
            write_wav(str(out_dir / "vocals.wav"), stems["vocals"], sr, bit_depth=depth)
            write_wav(str(out_dir / "accompaniment.wav"), stems["accompaniment"], sr, bit_depth=depth)
            written = ["vocals.wav", "accompaniment.wav"]
        else:
            written = []
            for name in ("drums", "bass", "other", "vocals"):
                write_wav(str(out_dir / f"{name}.wav"), stems[name], sr, bit_depth=depth)
                written.append(f"{name}.wav")

        report = {
            "file": str(path),
            "model": sep.model_name,
            "device": sep.device,
            "duration": round(act.duration, 3),
            "sample_rate": sr,
            "elapsed_seconds": round(elapsed, 2),
            "speed_vs_realtime": round(act.duration / elapsed, 2) if elapsed > 0 else 0.0,
            "two_stems": two_stems,
            "stems_written": written,
            "vocal": act.to_dict(),
        }
        (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "report.md").write_text(render_report_md(report, act), encoding="utf-8")

        if do_split:
            report["split"] = self.split_vocals(
                stems["vocals"], sr, out_dir / "sentences",
                speakers, file_index, file_total, do_emotion,
            )
        self.msgs.put(("log", f"输出 → {out_dir}"))
        return report

    def split_vocals(
        self,
        vocals,
        sr: int,
        out_dir: Path,
        speakers: str | int,
        file_index: int,
        file_total: int,
        do_emotion: bool = False,
    ) -> dict:
        """切句 → 识别文字 → 说话人分组（→ 情绪分组）→ 落盘；结果消息都走 msgs 队列。"""
        from .speech import SplitConfig, SpeakerTagger, Transcriber, models_root, process_vocals

        models = models_root()
        if getattr(self, "_transcriber", None) is None:
            self._transcriber = Transcriber(backend="auto", models_dir=models)
        if getattr(self, "_tagger", None) is None:
            self._tagger = SpeakerTagger(models)
        if do_emotion and getattr(self, "_emotion", None) is None:
            from .emotion import EmotionTagger

            self._emotion = EmotionTagger(models)

        cfg = SplitConfig(clip_sr="orig", speakers=speakers)
        total_sentences = [0]

        def on_progress(i: int, total: int) -> None:
            total_sentences[0] = total
            inner = i / max(total, 1)
            frac = ((file_index - 1) + inner) / max(file_total, 1)
            self.msgs.put(("progress", frac))
            self.msgs.put(("status", f"分句 {i}/{total}"))

        report = process_vocals(
            vocals, sr, out_dir, cfg,
            transcriber=self._transcriber, tagger=self._tagger,
            emotion_tagger=self._emotion if do_emotion else None,
            log=lambda m: self.msgs.put(("log", m)),
            on_progress=on_progress,
        )
        self.msgs.put(("status", f"完成 {file_index}/{file_total}"))
        emo = report.get("emotion_count") or {}
        emo_txt = (" / 情绪 " + "、".join(f"{k}{v}句" for k, v in emo.items())) if emo else ""
        self.msgs.put(("log", f"✓ 分句 {len(report['sentences'])} 句 / {report['speaker_count']} 个说话人{emo_txt}"))
        return report

    def drain(self) -> None:
        try:
            while True:
                kind, payload = self.msgs.get_nowait()
                if kind == "log":
                    text = str(payload)
                    tag = "ok" if text.startswith("✓") else "err" if ("✗" in text or "失败" in text) else ""
                    self.say(text, tag=tag)
                elif kind == "status":
                    self.status.configure(text=str(payload))
                elif kind == "hint":
                    self.hint.configure(text=str(payload))
                elif kind == "progress":
                    frac = float(payload)
                    self.bar.set_fraction(frac)
                    self.percent.configure(text=f"{frac*100:.0f}%")
                elif kind == "done":
                    count = int(payload)
                    self.bar.stop_sweep()
                    self.bar.set_fraction(1.0 if count else 0.0)
                    self.percent.configure(text="100%" if count else "0%")
                    self.run_btn.set_enabled(True)
                    self.run_btn.set_text("▶   开始处理")
                    self.status.configure(
                        text=f"完成 {count} 个" if count else "未完成", fg=OK if count else ERR,
                    )
                    self.pill.set("就绪" if count else "有错误", OK if count else ERR)
                    self.say(f"全部完成：{count} 个文件" if count else "任务失败", tag="head")
        except queue.Empty:
            pass
        self.root.after(100, self.drain)


def run() -> None:
    try:  # 高 DPI 下文字不糊
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    run()
