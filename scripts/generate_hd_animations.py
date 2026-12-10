"""
2x-Supersampled HD (1920x960 -> 960x480 Lanczos) Animation Generator for
Repo 11: dipolar-gpu-llm-kernels.

Generates 2 paired MP4 (H.264 CRF 17) + GIF (240-color palettegen) animations
using Win32 GDI antialiased TrueType rendering (Segoe UI, zero tofu glyphs):
  1. 01_e8_llm_quantization_mse_and_speed.mp4/.gif
  2. 02_branchless_rmsnorm_and_adam_stability.mp4/.gif
"""
import ctypes
import math
import subprocess
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "figures" / "animations"
OUT_DIR.mkdir(parents=True, exist_ok=True)

W, H = 960, 480
SW, SH = W * 2, H * 2
FPS = 30
FRAMES = 120

gdi32 = ctypes.windll.gdi32
user32 = ctypes.windll.user32


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", ctypes.c_uint32), ("biWidth", ctypes.c_int32),
        ("biHeight", ctypes.c_int32), ("biPlanes", ctypes.c_uint16),
        ("biBitCount", ctypes.c_uint16), ("biCompression", ctypes.c_uint32),
        ("biSizeImage", ctypes.c_uint32), ("biXPelsPerMeter", ctypes.c_int32),
        ("biYPelsPerMeter", ctypes.c_int32), ("biClrUsed", ctypes.c_uint32),
        ("biClrImportant", ctypes.c_uint32),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", ctypes.c_uint32 * 3)]


def rgb(r: int, g: int, b: int) -> int:
    return (b << 16) | (g << 8) | r


class Canvas2x:
    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.hdc = gdi32.CreateCompatibleDC(0)
        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        self.bits = ctypes.c_void_p()
        self.hbmp = gdi32.CreateDIBSection(self.hdc, ctypes.byref(bmi), 0, ctypes.byref(self.bits), 0, 0)
        gdi32.SelectObject(self.hdc, self.hbmp)
        gdi32.SetBkMode(self.hdc, 1)
        self.fonts = {}

    def font(self, size: int, bold: bool = False):
        key = (size, bold)
        if key not in self.fonts:
            self.fonts[key] = gdi32.CreateFontW(
                -size, 0, 0, 0, 700 if bold else 400, 0, 0, 0, 1, 0, 0, 5, 0, "Segoe UI"
            )
        return self.fonts[key]

    def clear(self, r: int, g: int, b: int):
        brush = gdi32.CreateSolidBrush(rgb(r, g, b))
        rect = (ctypes.c_long * 4)(0, 0, self.w, self.h)
        user32.FillRect(self.hdc, rect, brush)
        gdi32.DeleteObject(brush)

    def fill_rect(self, x0: int, y0: int, x1: int, y1: int, color: int):
        brush = gdi32.CreateSolidBrush(color)
        rect = (ctypes.c_long * 4)(x0, y0, x1, y1)
        user32.FillRect(self.hdc, rect, brush)
        gdi32.DeleteObject(brush)

    def stroke_rect(self, x0: int, y0: int, x1: int, y1: int, color: int, width: int = 2):
        pen = gdi32.CreatePen(0, width, color)
        old_p = gdi32.SelectObject(self.hdc, pen)
        old_b = gdi32.SelectObject(self.hdc, gdi32.GetStockObject(5))
        gdi32.Rectangle(self.hdc, x0, y0, x1, y1)
        gdi32.SelectObject(self.hdc, old_p)
        gdi32.SelectObject(self.hdc, old_b)
        gdi32.DeleteObject(pen)

    def line(self, x0: int, y0: int, x1: int, y1: int, color: int, width: int = 2):
        pen = gdi32.CreatePen(0, width, color)
        old = gdi32.SelectObject(self.hdc, pen)
        gdi32.MoveToEx(self.hdc, x0, y0, None)
        gdi32.LineTo(self.hdc, x1, y1)
        gdi32.SelectObject(self.hdc, old)
        gdi32.DeleteObject(pen)

    def circle(self, cx: int, cy: int, rad: int, fill_col: int, stroke_col: int = None, width: int = 2):
        pen = gdi32.CreatePen(0, width, stroke_col if stroke_col is not None else fill_col)
        brush = gdi32.CreateSolidBrush(fill_col)
        old_p = gdi32.SelectObject(self.hdc, pen)
        old_b = gdi32.SelectObject(self.hdc, brush)
        gdi32.Ellipse(self.hdc, cx - rad, cy - rad, cx + rad, cy + rad)
        gdi32.SelectObject(self.hdc, old_p)
        gdi32.SelectObject(self.hdc, old_b)
        gdi32.DeleteObject(pen)
        gdi32.DeleteObject(brush)

    def text(self, x: int, y: int, s: str, size: int, color: int, bold: bool = False):
        gdi32.SelectObject(self.hdc, self.font(size, bold))
        gdi32.SetTextColor(self.hdc, color)
        gdi32.TextOutW(self.hdc, x, y, s, len(s))

    def to_bgra_bytes(self) -> bytes:
        return ctypes.string_at(self.bits.value, self.w * self.h * 4)

    def close(self):
        for f in self.fonts.values():
            gdi32.DeleteObject(f)
        gdi32.DeleteObject(self.hbmp)
        gdi32.DeleteDC(self.hdc)


def encode_video_and_gif(stem: str, frame_iter):
    mp4 = OUT_DIR / f"{stem}.mp4"
    gif = OUT_DIR / f"{stem}.gif"
    pal = OUT_DIR / f"{stem}_pal.png"

    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgra", "-s", f"{SW}x{SH}", "-r", str(FPS), "-i", "-",
        "-vf", f"scale={W}:{H}:flags=lanczos",
        "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    for raw in frame_iter:
        proc.stdin.write(raw)
    proc.stdin.close()
    err = proc.stderr.read()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg mp4 failed: {err.decode(errors='ignore')}")

    subprocess.run(
        ["ffmpeg", "-y", "-i", str(mp4), "-vf", "fps=20,palettegen=max_colors=240:stats_mode=diff", str(pal)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(mp4), "-i", str(pal),
         "-lavfi", "fps=20 [x]; [x][1:v] paletteuse=dither=sierra2_4a", str(gif)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    pal.unlink(missing_ok=True)
    print(f"Generated {mp4.name} ({mp4.stat().st_size//1024} KB) + {gif.name} ({gif.stat().st_size//1024} KB)")


def render_e8_quantization():
    cv = Canvas2x(SW, SH)
    C_BG = (8, 12, 22)
    C_PANEL = rgb(16, 23, 38)
    C_BORDER = rgb(40, 58, 92)
    C_CYAN = rgb(56, 189, 248)
    C_EMERALD = rgb(52, 211, 153)
    C_ROSE = rgb(251, 113, 133)
    C_AMBER = rgb(251, 191, 36)
    C_TEXT = rgb(232, 240, 252)
    C_MUTED = rgb(148, 166, 196)

    e8_frames = 180  # 6.0s smooth seamless loop
    for f in range(e8_frames):
        t = 2.0 * math.pi * f / e8_frames
        cv.clear(*C_BG)

        cv.text(44, 26, "E8 LATTICE LLM WEIGHT QUANTIZATION: O(8) TABLE-FREE (0 B LUT)", 32, C_TEXT, True)
        cv.text(44, 68, "13.941x Faster on RTX 5060 Ti (240.94 G scalars/s) · 8.675x on AMD Radeon iGPU · -14.65% MSE vs INT4", 22, C_MUTED)

        # Left Panel: E8 Coxeter-Petrie 2D Projection with Smooth Seamless Weight Snapping
        lx0, ly0, lx1, ly1 = 44, 116, 940, 830
        cv.fill_rect(lx0, ly0, lx1, ly1, C_PANEL)
        cv.stroke_rect(lx0, ly0, lx1, ly1, C_BORDER, 3)
        cv.text(lx0 + 24, ly0 + 18, "E8 = D8 U (D8 + 1/2) 240-Root Shell (Coxeter Projection)", 23, C_CYAN, True)

        cx, cy = (lx0 + lx1) // 2, (ly0 + ly1) // 2 + 12
        # Steady Coxeter projection so the eye clearly tracks each nearest-lattice snap
        rings = [245, 190, 134, 78]
        lattice_pts = []
        for r_idx, rad in enumerate(rings):
            col_ring = C_CYAN if r_idx % 2 == 0 else C_EMERALD
            phase = math.pi / 30.0 if r_idx % 2 == 1 else 0.0
            for k in range(30):
                ang = (k / 30.0) * 2.0 * math.pi + phase
                px = int(cx + rad * math.cos(ang))
                py = int(cy + rad * math.sin(ang))
                lattice_pts.append((px, py))
                if r_idx < 2:
                    ang2 = ((k + 7) / 30.0) * 2.0 * math.pi + phase
                    cv.line(px, py, int(cx + rad * math.cos(ang2)), int(cy + rad * math.sin(ang2)), rgb(24, 46, 74), 1)
                cv.circle(px, py, 5 if r_idx == 0 else 4, col_ring)

        # Subtle smooth trail behind the FP32 weight vector w (100% closed seamless loop)
        def weight_pos(tt):
            rr = 158.0 + 56.0 * math.cos(2.0 * tt)
            return int(cx + rr * math.cos(tt)), int(cy + rr * math.sin(tt))

        for tr in range(18, 0, -1):
            t_prev = 2.0 * math.pi * ((f - tr) % e8_frames) / e8_frames
            t_next = 2.0 * math.pi * ((f - tr + 1) % e8_frames) / e8_frames
            x0, y0 = weight_pos(t_prev)
            x1, y1 = weight_pos(t_next)
            fade = int(45 + 140 * (1.0 - tr / 18.0))
            cv.line(x0, y0, x1, y1, rgb(fade, int(fade * 0.45), int(fade * 0.55)), 3)

        wx, wy = weight_pos(t)
        sx, sy = min(lattice_pts, key=lambda p: (p[0] - wx) ** 2 + (p[1] - wy) ** 2)
        # Soft Voronoi highlight ring around snapped E8 vertex q
        cv.circle(sx, sy, 22, C_PANEL, C_AMBER, 2)
        cv.line(wx, wy, sx, sy, C_AMBER, 4)
        cv.circle(wx, wy, 10, C_ROSE, C_TEXT, 2)
        cv.circle(sx, sy, 12, C_AMBER, C_TEXT, 3)

        # Clear legend at bottom of left panel
        cv.circle(lx0 + 36, ly1 - 32, 8, C_ROSE, C_TEXT, 2)
        cv.text(lx0 + 54, ly1 - 44, "FP32 weight w", 19, C_ROSE, True)
        cv.circle(lx0 + 240, ly1 - 32, 8, C_AMBER, C_TEXT, 2)
        cv.text(lx0 + 258, ly1 - 44, "Nearest E8 point q (O(8) snap)", 19, C_AMBER, True)

        # Right Panel: Measured Hardware Latency + MSE Reduction
        rx0, ry0, rx1, ry1 = 980, 116, 1876, 830
        cv.fill_rect(rx0, ry0, rx1, ry1, C_PANEL)
        cv.stroke_rect(rx0, ry0, rx1, ry1, C_BORDER, 3)
        cv.text(rx0 + 24, ry0 + 20, "Measured Vulkan 1.4 Latency & Quantization MSE", 24, C_EMERALD, True)
        cv.text(rx0 + 24, ry0 + 54, "25 Paired Interleaved Trials · 0 NaN · 0 Bytes LUT Memory", 20, C_MUTED)

        # RTX 5060 Ti bars
        by1 = ry0 + 125
        cv.text(rx0 + 30, by1, "RTX 5060 Ti (524K 8D-blocks x 4 iters = 16.78M weights)", 21, C_TEXT, True)
        cv.fill_rect(rx0 + 30, by1 + 38, rx0 + 780, by1 + 78, C_ROSE)
        cv.text(rx0 + 44, by1 + 43, "240-Root Codebook Scan: 0.971 ms", 21, C_TEXT, True)
        w1 = max(54, int(750 * (0.070 / 0.971)))
        cv.fill_rect(rx0 + 30, by1 + 92, rx0 + 30 + w1, by1 + 132, C_EMERALD)
        cv.text(rx0 + 44 + w1, by1 + 97, "O(8) Table-Free E8: 0.070 ms (13.941x faster!)", 22, C_EMERALD, True)

        # AMD Radeon iGPU bars
        by2 = ry0 + 315
        cv.text(rx0 + 30, by2, "AMD Radeon iGPU (65K 8D-blocks x 2 iters)", 21, C_TEXT, True)
        cv.fill_rect(rx0 + 30, by2 + 38, rx0 + 780, by2 + 78, C_ROSE)
        cv.text(rx0 + 44, by2 + 43, "240-Root Codebook Scan: 1.188 ms", 21, C_TEXT, True)
        w2 = max(86, int(750 * (0.137 / 1.188)))
        cv.fill_rect(rx0 + 30, by2 + 92, rx0 + 30 + w2, by2 + 132, C_CYAN)
        cv.text(rx0 + 44 + w2, by2 + 97, "O(8) Table-Free E8: 0.137 ms (8.675x faster!)", 22, C_CYAN, True)

        # MSE comparison card
        my = ry0 + 505
        cv.fill_rect(rx0 + 30, my, rx1 - 30, ry1 - 30, rgb(12, 20, 34))
        cv.stroke_rect(rx0 + 30, my, rx1 - 30, ry1 - 30, C_BORDER, 2)
        cv.text(rx0 + 50, my + 18, "8D Gaussian LLM Weight MSE (20,000 blocks, covolume = 1):", 21, C_AMBER, True)
        cv.text(rx0 + 50, my + 58, "Scalar Z^8 (INT4): 0.083637   vs   Conway-Sloane E8: 0.071381  (-14.65% MSE)", 21, C_TEXT, True)
        cv.text(rx0 + 50, my + 100, "Lean 4 Proved: E8 = D8 U (D8 + 1/2) has exact even integer squared norm", 20, C_EMERALD)

        cv.text(44, 868, "airoman/dipolar-e8-llm  ·  Lean 4 Formalized (31 Declarations, 0 sorry)  ·  Vulkan 1.4 / Metal / CUDA / WGSL", 22, C_MUTED)
        yield cv.to_bgra_bytes()
    cv.close()


def render_rmsnorm_and_adam():
    cv = Canvas2x(SW, SH)
    C_BG = (8, 12, 22)
    C_PANEL = rgb(16, 23, 38)
    C_BORDER = rgb(40, 58, 92)
    C_CYAN = rgb(56, 189, 248)
    C_EMERALD = rgb(52, 211, 153)
    C_ROSE = rgb(251, 113, 133)
    C_AMBER = rgb(251, 191, 36)
    C_TEXT = rgb(232, 240, 252)
    C_MUTED = rgb(148, 166, 196)

    for f in range(FRAMES):
        t = 2.0 * math.pi * f / FRAMES
        cv.clear(*C_BG)

        cv.text(44, 26, "BRANCHLESS ZERO-NaN DIPOLAR RMSNorm & AdamW FOR MASSIVE LLMs", 32, C_TEXT, True)
        cv.text(44, 68, "RTX 5060 Ti: 1.58 T scalars/s RMSNorm · 1.42 T scalars/s AdamW · AMD iGPU: +10.4% RMSNorm / +8.2% AdamW", 22, C_MUTED)

        # Left Panel: Dead-Neuron Singularity Plot sqrt(ms)/(ms + eps^2) vs 1/sqrt(ms)
        lx0, ly0, lx1, ly1 = 44, 116, 1020, 830
        cv.fill_rect(lx0, ly0, lx1, ly1, C_PANEL)
        cv.stroke_rect(lx0, ly0, lx1, ly1, C_BORDER, 3)
        cv.text(lx0 + 24, ly0 + 18, "Dead-Neuron Singularity Immunity: ms -> 0 (v -> 0)", 24, C_EMERALD, True)
        cv.text(lx0 + 24, ly0 + 52, "Lean 4 Proved: 0 <= sqrt(ms)/(ms + eps^2) <= 1/(2*eps), vanishes at ms = 0", 20, C_MUTED)

        gx0, gy0, gx1, gy1 = lx0 + 70, ly0 + 125, lx1 - 50, ly1 - 150
        cv.line(gx0, gy1, gx1, gy1, C_MUTED, 3)
        cv.line(gx0, gy0, gx0, gy1, C_MUTED, 3)

        eps = 0.22
        ceil_val = 1.0 / (2.0 * eps)
        y_max = ceil_val * 1.35
        y_ceil = int(gy1 - (ceil_val / y_max) * (gy1 - gy0))
        cv.line(gx0, y_ceil, gx1, y_ceil, C_AMBER, 2)
        cv.text(gx0 + 16, y_ceil - 30, f"Exact Global Ceiling 1/(2*eps) = {ceil_val:.2f}", 20, C_AMBER, True)

        prev_c, prev_d = None, None
        steps = 120
        for i in range(steps + 1):
            ms = 1.0 * (i / steps)
            px = int(gx0 + (gx1 - gx0) * (i / steps))
            d_val = math.sqrt(ms) / (ms + eps * eps)
            py_d = int(gy1 - (d_val / y_max) * (gy1 - gy0))
            if prev_d is not None:
                cv.line(prev_d[0], prev_d[1], px, py_d, C_EMERALD, 5)
            prev_d = (px, py_d)
            if i >= 2:
                c_val = min(y_max, 1.0 / math.sqrt(ms))
                py_c = int(gy1 - (c_val / y_max) * (gy1 - gy0))
                if prev_c is not None:
                    cv.line(prev_c[0], prev_c[1], px, py_c, C_ROSE, 4)
                prev_c = (px, py_c)

        # Animated probe sliding all the way to ms = 0 (dead neuron!)
        p_ms = 0.5 * (1.0 - math.cos(t))
        p_x = int(gx0 + (gx1 - gx0) * p_ms)
        p_val = math.sqrt(p_ms) / (p_ms + eps * eps)
        p_y = int(gy1 - (p_val / y_max) * (gy1 - gy0))
        cv.circle(p_x, p_y, 12, C_EMERALD, C_TEXT, 3)
        cv.text(lx0 + 40, ly1 - 110, f"Activation Variance ms = {p_ms:.4f}   ->   Dipolar Gain = {p_val:.4f} (0 NaN)", 22, C_TEXT, True)
        cv.text(lx0 + 40, ly1 - 64, "Green: Dipolar sqrt(ms)/(ms+eps^2)   |   Red: Classical 1/sqrt(ms) -> +Inf/NaN", 20, C_MUTED)

        # Right Panel: Multi-GPU Throughput & Speedup Summary
        rx0, ry0, rx1, ry1 = 1060, 116, 1876, 830
        cv.fill_rect(rx0, ry0, rx1, ry1, C_PANEL)
        cv.stroke_rect(rx0, ry0, rx1, ry1, C_BORDER, 3)
        cv.text(rx0 + 24, ry0 + 20, "Measured Vulkan 1.4 Throughput (536.9M Scalars)", 24, C_CYAN, True)
        cv.text(rx0 + 24, ry0 + 54, "20% Adversarial Dead Neurons (0.0) · 0 Non-Finite", 20, C_MUTED)

        cards = [
            ("RTX 5060 Ti · RMSNorm", "1,579.18 G scalars/s", "0.340 ms (1.006x MinRatio) · 0 if · 0 NaN", C_EMERALD),
            ("RTX 5060 Ti · AdamW", "1,416.99 G scalars/s", "0.379 ms vs 0.383 ms (1.011x) · Bounded Step", C_CYAN),
            ("AMD Radeon iGPU · RMSNorm", "63.75 G scalars/s", "0.790 ms vs 0.871 ms (1.104x faster!)", C_EMERALD),
            ("AMD Radeon iGPU · AdamW", "40.75 G scalars/s", "1.235 ms vs 1.336 ms (1.082x faster!)", C_AMBER),
        ]
        for idx, (title, metric, sub, col) in enumerate(cards):
            cy0 = ry0 + 115 + idx * 142
            cv.fill_rect(rx0 + 28, cy0, rx1 - 28, cy0 + 122, rgb(12, 20, 34))
            cv.stroke_rect(rx0 + 28, cy0, rx1 - 28, cy0 + 122, C_BORDER, 2)
            cv.text(rx0 + 46, cy0 + 14, title, 21, C_MUTED, True)
            cv.text(rx0 + 46, cy0 + 44, metric, 28, col, True)
            cv.text(rx0 + 46, cy0 + 84, sub, 19, C_TEXT)

        cv.text(44, 868, "airoman/dipolar-e8-llm  ·  Lean 4 Formalized (31 Declarations, 0 sorry)  ·  Vulkan 1.4 / Metal / CUDA / WGSL", 22, C_MUTED)
        yield cv.to_bgra_bytes()
    cv.close()


if __name__ == "__main__":
    encode_video_and_gif("01_e8_llm_quantization_mse_and_speed", render_e8_quantization())
    encode_video_and_gif("02_branchless_rmsnorm_and_adam_stability", render_rmsnorm_and_adam())
