"""把 GUI 窗口截成 BMP/PNG（纯标准库，不依赖 Pillow），用于改界面时自查。

用法：
    .venv\\Scripts\\python.exe scripts\\screenshot.py out.png [--wait 1.5]

原理：进程内拿到 Tk 窗口的真实 HWND（**不是** MainWindowHandle，那个经常是控制台），
用 PrintWindow 把窗口内容画到内存 DC，再用 GetDIBits 取像素，最后手写 PNG。
"""

from __future__ import annotations

import ctypes
import struct
import sys
import zlib
from ctypes import wintypes
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import tkinter as tk  # noqa: E402

from vocalsep.gui import App  # noqa: E402

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


def grab(hwnd: int) -> tuple[int, int, bytes]:
    """返回 (宽, 高, 每行 RGBA 的原始字节，自上而下)。"""
    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    width, height = rect.right - rect.left, rect.bottom - rect.top
    if width <= 0 or height <= 0:
        raise RuntimeError(f"窗口尺寸异常：{width}x{height}")

    hdc = user32.GetWindowDC(hwnd)
    mem_dc = gdi32.CreateCompatibleDC(hdc)
    bitmap = gdi32.CreateCompatibleBitmap(hdc, width, height)
    gdi32.SelectObject(mem_dc, bitmap)
    user32.PrintWindow(hwnd, mem_dc, 2)

    info = BITMAPINFO()
    info.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    info.bmiHeader.biWidth = width
    info.bmiHeader.biHeight = -height  # 负数 = 自上而下
    info.bmiHeader.biPlanes = 1
    info.bmiHeader.biBitCount = 32
    info.bmiHeader.biCompression = 0  # BI_RGB

    buf = ctypes.create_string_buffer(width * height * 4)
    gdi32.GetDIBits(mem_dc, bitmap, 0, height, buf, ctypes.byref(info), 0)

    gdi32.DeleteObject(bitmap)
    gdi32.DeleteDC(mem_dc)
    user32.ReleaseDC(hwnd, hdc)
    return width, height, buf.raw


def grab_screen(hwnd: int) -> tuple[int, int, bytes]:
    """从屏幕 DC 直接抓（能拍到 DWM 合成的深色标题栏，PrintWindow 拍不到）。"""
    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    width, height = rect.right - rect.left, rect.bottom - rect.top
    if width <= 0 or height <= 0:
        raise RuntimeError(f"窗口尺寸异常：{width}x{height}")

    user32.SetForegroundWindow(hwnd)
    screen_dc = user32.GetDC(0)
    mem_dc = gdi32.CreateCompatibleDC(screen_dc)
    bitmap = gdi32.CreateCompatibleBitmap(screen_dc, width, height)
    gdi32.SelectObject(mem_dc, bitmap)
    gdi32.BitBlt(mem_dc, 0, 0, width, height, screen_dc, rect.left, rect.top, 0x00CC0020)

    info = BITMAPINFO()
    info.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    info.bmiHeader.biWidth = width
    info.bmiHeader.biHeight = -height
    info.bmiHeader.biPlanes = 1
    info.bmiHeader.biBitCount = 32
    info.bmiHeader.biCompression = 0
    buf = ctypes.create_string_buffer(width * height * 4)
    gdi32.GetDIBits(mem_dc, bitmap, 0, height, buf, ctypes.byref(info), 0)

    gdi32.DeleteObject(bitmap)
    gdi32.DeleteDC(mem_dc)
    user32.ReleaseDC(0, screen_dc)
    return width, height, buf.raw


def write_png(path: Path, width: int, height: int, rgba: bytes) -> None:
    """手写 PNG（BGRA -> RGBA，逐行过滤类型 0）。"""
    raw = bytearray()
    for y in range(height):
        row = rgba[y * width * 4:(y + 1) * width * 4]
        raw.append(0)
        for x in range(width):
            b, g, r, a = row[x * 4:x * 4 + 4]
            raw += bytes((r, g, b, 255 if a else 255))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def analyse(path: Path, width: int, height: int, rgba: bytes) -> None:
    """打印配色统计，用来判断渲染出来的是不是设计稿那套深色青蓝配色。"""
    counts: dict[tuple[int, int, int], int] = {}
    total = light = cyan = 0
    for y in range(0, height, 3):
        for x in range(0, width, 3):
            i = (y * width + x) * 4
            b, g, r = rgba[i], rgba[i + 1], rgba[i + 2]
            total += 1
            counts[(r, g, b)] = counts.get((r, g, b), 0) + 1
            if r > 200 and g > 200 and b > 200:
                light += 1
            if b > 120 and g > 120 and r < b - 40:
                cyan += 1
    print(f"文件      : {path}  ({width}x{height})")
    print(f"纯白占比  : {light / total:.1%}（文字；过大说明有白底控件漏出来）")
    print(f"青色占比  : {cyan / total:.2%}（设计里应该是 0.5%~5%）")
    print(f"颜色数    : {len(counts)}")
    for color, n in sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:6]:
        print(f"  {color!s:<18} {n / total:.1%}")


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "gui.png")
    wait = 1.2
    if "--wait" in sys.argv:
        wait = float(sys.argv[sys.argv.index("--wait") + 1])

    root = tk.Tk()
    App(root)
    root.update()
    root.after(int(wait * 1000))
    root.update()

    hwnd = user32.GetParent(root.winfo_id()) or root.winfo_id()
    if "--screen" in sys.argv:
        # 置顶一下，保证屏幕截到的是自己而不是背后的控制台
        root.attributes("-topmost", True)
        root.after(int(wait * 1000))
        root.update()
        width, height, rgba = grab_screen(hwnd)
        root.attributes("-topmost", False)
    else:
        width, height, rgba = grab(hwnd)
    write_png(out, width, height, rgba)
    analyse(out, width, height, rgba)
    root.destroy()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
