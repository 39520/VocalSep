"""VocalSep 打包入口。

- 带参数：走命令行（`VocalSep.exe separate "歌.mp3"`），便于脚本化与自检；
- 不带参数：隐藏控制台，打开图形界面（双击即用）。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _guard_open() -> None:
    """把「没写 encoding 的文本 open()」默认成 UTF-8。

    中文 Windows 上 locale 是 GBK，demucs 读自带的 yaml（``repo.py`` 里
    ``open(yaml_file)`` 没写 encoding）会因为文件里有非 GBK 字节直接崩：
    ``UnicodeDecodeError: 'gbk' codec can't decode byte 0xfe``。
    """
    import builtins
    import io
    import pathlib

    if getattr(builtins, "_vocalsep_guarded", False):
        return

    _open = io.open

    def open(file, mode="r", buffering=-1, encoding=None, errors=None, newline=None, closefd=True, opener=None):
        if encoding is None and "b" not in mode:
            encoding = "utf-8"
        return _open(file, mode, buffering, encoding, errors, newline, closefd, opener)

    builtins.open = open
    io.open = open

    # pathlib 会自己给 io.open 传 encoding=None，绕过了上面的包装，单独兜一层
    _path_open = pathlib.Path.open
    _path_read_text = pathlib.Path.read_text

    def path_open(self, mode="r", buffering=-1, encoding=None, errors=None, newline=None):
        if encoding is None and "b" not in mode:
            encoding = "utf-8"
        return _path_open(self, mode, buffering, encoding, errors, newline)

    def _note_non_utf8(path) -> None:
        import tempfile
        import traceback

        try:
            target = Path(tempfile.gettempdir()) / "vocalsep_text.log"
            caller = "".join(traceback.format_stack(limit=6)[:-2])
            size = path.stat().st_size if path.exists() else -1
            head = ""
            try:
                with open(path, "rb") as fh:
                    head = fh.read(8).hex(" ")
            except OSError as exc:
                head = f"<读取失败 {exc}>"
            with target.open("a", encoding="utf-8") as fh:
                fh.write(f"path={path}\nsize={size} head={head}\ncaller:\n{caller}\n---\n")
        except OSError:
            pass

    def path_read_text(self, encoding=None, errors=None):
        try:
            return _path_read_text(self, encoding=encoding or "utf-8", errors=errors)
        except UnicodeDecodeError:
            _note_non_utf8(self)
            # 有些元数据/缓存文件不是 UTF-8（本机实测有 0x8a 开头的）；
            # 读不出正常文本时用替换字符硬读，别让整条流程崩在这一步。
            return _path_read_text(self, encoding=encoding or "utf-8", errors="replace")

    pathlib.Path.open = path_open
    pathlib.Path.read_text = path_read_text
    builtins._vocalsep_guarded = True


def _guard_metadata() -> None:
    """让 importlib.metadata 读元数据时容忍非 UTF-8 文件。

    torch 2.7 在 import 末尾会调 ``entry_points(group='torch.backends')``，
    而 ``PathDistribution.read_text()`` 对每个 dist-info 都按 UTF-8 硬解；
    包里只要有任意一个元数据文件不是 UTF-8（本机实测踩到 0x8a），
    ``import torch`` 就整条崩在 UnicodeDecodeError 上。
    """
    import importlib.metadata as md

    if getattr(md, "_vocalsep_guarded", False):
        return

    _read_text = md.PathDistribution.read_text

    def read_text(self, filename):
        try:
            return _read_text(self, filename)
        except UnicodeDecodeError:
            try:
                import tempfile

                target = Path(tempfile.gettempdir()) / "vocalsep_metadata.log"
                with target.open("a", encoding="utf-8") as fh:
                    fh.write(f"{self._path} / {filename}\n")
            except OSError:
                pass
            return ""  # 当作没有这条元数据，别让整个 import 挂掉

    md.PathDistribution.read_text = read_text
    md._vocalsep_guarded = True


def _guard_inspect() -> None:
    """源码不可得时让 ``inspect.getsource`` 返回空串而不是抛 OSError。

    torch 的 ``utils/_config_module.install_config_module()`` 无条件调用
    ``inspect.getsource(module)`` 来解析 ``@compile_ignored`` 注释；冻结环境里
    模块源码往往查不到（``__file__`` 指向包内不存在的位置），直接
    ``OSError: could not get source code`` 让 ``import torch`` 崩掉。
    返回空串时它解析出空的 ignored 集合，功能不受影响。
    """
    import inspect

    if getattr(inspect, "_vocalsep_guarded", False):
        return

    _getsource = inspect.getsource

    def _note(obj) -> None:
        """留个现场：谁要源码但拿不到。"""
        import tempfile

        try:
            target = Path(tempfile.gettempdir()) / "vocalsep_src.log"
            with target.open("a", encoding="utf-8") as fh:
                fh.write(f"{getattr(obj, '__file__', None) or obj!r}\n")
        except OSError:
            pass

    def getsource(object, *args, **kwargs):
        try:
            return _getsource(object, *args, **kwargs)
        except (OSError, TypeError):
            _note(object)
            return ""

    inspect.getsource = getsource
    inspect._vocalsep_guarded = True


def _guard_linecache() -> None:
    """让打包环境里的源码查找既不崩、又尽量查得到。

    两个坑：
    1. PyInstaller 的 import loader 在 ``get_source()`` 里直接 decode 磁盘上的 .py；
       包里有空文件/二进制文件时 ``tokenize.detect_encoding`` 抛 SyntaxError，
       而 linecache 只捕获 ImportError/OSError → 异常冒到调用方。
       torch 在 import 时就调 ``traceback.format_stack()``（cuda/__init__.py 的 _lazy_call），
       冻结环境里 ``import torch`` 会直接崩。→ 兜成「查不到就当没有」。
    2. 冻结模块的 ``__file__`` 指向 ``xxx.pyc``（磁盘上并不存在），而包里有同目录的 ``xxx.py``。
       ``inspect.getsource()`` / torch 的 ``_config_module`` 依赖源码，拿不到就抛
       ``OSError: could not get source code``。→ 找不到时退回去读同名 .py。
    """
    import linecache
    import os as _os

    if getattr(linecache, "_vocalsep_guarded", False):
        return

    _getlines = linecache.getlines
    _getline = linecache.getline

    def _roots():
        out = [""]
        meipass = getattr(sys, "_MEIPASS", "")
        if meipass:
            out.append(meipass)
        try:
            exe_dir = str(Path(sys.executable).resolve().parent)
        except OSError:
            exe_dir = ""
        if exe_dir:
            out.append(exe_dir)
            out.append(_os.path.join(exe_dir, "_internal"))
        return out

    def _resolve_source(filename):
        """冻结模块的 __file__ 可能是相对路径、还可能以 .pyc 结尾；找到真实存在的 .py。"""
        seen = set()
        for root in _roots():
            cand = filename if not root else _os.path.join(root, filename)
            alts = [cand]
            if cand.endswith((".pyc", ".pyo")):
                alts.append(cand[:-1])
            alts.append(cand + ".py")
            for alt in alts:
                if alt not in seen:
                    seen.add(alt)
                    if _os.path.isfile(alt):
                        return alt
        return None

    def getlines(filename, module_globals=None):
        try:
            lines = _getlines(filename, module_globals)
        except Exception:  # noqa: BLE001 - 任何源码查找失败都不该让程序崩
            lines = []
        if lines or not isinstance(filename, str):
            return lines or []
        resolved = _resolve_source(filename)
        if resolved is None:
            return []
        try:
            return _getlines(resolved, module_globals) or []
        except Exception:  # noqa: BLE001
            return []

    def getline(filename, lineno, module_globals=None):
        try:
            line = _getline(filename, lineno, module_globals)
        except Exception:  # noqa: BLE001
            line = ""
        if line or not isinstance(filename, str):
            return line or ""
        resolved = _resolve_source(filename)
        if resolved is None:
            return ""
        try:
            return _getline(resolved, lineno, module_globals) or ""
        except Exception:  # noqa: BLE001
            return ""

    linecache.getlines = getlines
    linecache.getline = getline
    linecache._vocalsep_guarded = True


def _setup_env() -> None:
    """打包后把「随包权重」指给 torch，并默认离线（避免 HF 首次运行卡住）。"""
    if getattr(sys, "frozen", False):
        base = Path(sys.executable).resolve().parent
    else:
        base = Path(__file__).resolve().parent

    # onedir 打包时 datas 落在 _internal\ 下（sys._MEIPASS 就指向那里），
    # 所以三个位置都找一遍，谁有 hub\checkpoints 就用谁。
    candidates = [
        Path(getattr(sys, "_MEIPASS", base)),
        base,
        base / "_internal",
    ]
    for c in candidates:
        if (c / "torch_home" / "hub" / "checkpoints").is_dir():
            os.environ.setdefault("TORCH_HOME", str(c / "torch_home"))
            break
    # 强制 HF 分支快速失败，直接命中本地/随包权重（没网也能用）
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    # 说话人模型缺失时用镜像直链补（huggingface.co 在这边连不上）
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def _hide_console() -> None:
    if os.name != "nt":
        return
    try:
        import ctypes

        hwnd = ctypes.windll.kernel32.GetConsoleWindow()
        if hwnd:
            ctypes.windll.user32.ShowWindow(hwnd, 0)  # SW_HIDE
    except Exception:
        pass  # 没有控制台就算了，不影响 GUI


def _crash_log(exc: BaseException) -> None:
    """打包后崩了也留下证据：写文件 + 打 stderr，但绝不依赖 linecache 读源码。"""
    import tempfile

    lines = [f"{type(exc).__name__}: {exc}"]
    tb = exc.__traceback__
    while tb is not None:
        code = tb.tb_frame.f_code
        lines.append(f"  at {code.co_filename}:{tb.tb_lineno} in {code.co_name}")
        tb = tb.tb_next

    text = "\n".join(lines)
    target = Path(os.environ.get("VOCALSEP_CRASH_LOG") or (Path(tempfile.gettempdir()) / "vocalsep_crash.log"))
    try:
        target.write_text(text + "\n", encoding="utf-8")
        lines.append(f"（详细堆栈已写入 {target}）")
    except OSError:
        pass
    for line in lines:
        try:
            print(line, file=sys.stderr)
        except UnicodeEncodeError:
            print(line.encode("ascii", "replace").decode("ascii"), file=sys.stderr)


def _debug_read(target: str) -> int:
    """诊断用：在打包环境里核对某个文件的读取行为（--debug-read <文件>）。"""
    import os as _os

    p = Path(target)
    print(f"path        = {p}")
    print(f"exists      = {p.exists()}")
    try:
        print(f"stat.size   = {p.stat().st_size}")
    except OSError as exc:
        print(f"stat error  = {exc}")

    raw = b""
    try:
        with _open_raw(p) as fh:
            raw = fh.read()
        print(f"io.open     = {len(raw)} bytes, head={raw[:12].hex(' ')}")
    except OSError as exc:
        print(f"io.open err = {exc}")
    try:
        data = p.read_bytes()
        print(f"read_bytes  = {len(data)} bytes, head={data[:12].hex(' ')}")
    except OSError as exc:
        print(f"read_bytes  = {exc}")
    try:
        fd = _os.open(str(p), _os.O_RDONLY | getattr(_os, "O_BINARY", 0))
        try:
            head = _os.read(fd, 16)
        finally:
            _os.close(fd)
        print(f"os.read     = head={head.hex(' ')}")
    except OSError as exc:
        print(f"os.read err = {exc}")
    print(f"listed      = {sorted(x.name for x in p.parent.iterdir())[:6]}")
    return 0


_RAW_OPEN = open  # 在最早期捕获，避免被 _guard_open 包装


def _open_raw(path):
    return _RAW_OPEN(path, "rb")


def main() -> int:
    _guard_linecache()
    _guard_open()
    _guard_inspect()
    _guard_metadata()
    _setup_env()
    args = sys.argv[1:]
    if args and args[0] == "--debug-read":
        return _debug_read(args[1] if len(args) > 1 else ".")
    if args:
        from vocalsep.cli import main as cli_main

        return cli_main(args)

    _hide_console()
    from vocalsep.gui import run

    run()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001 - 打包环境里要留证据，不能静默
        _crash_log(exc)
        raise SystemExit(1)
