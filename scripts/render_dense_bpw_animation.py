#!/usr/bin/env python3
"""Render HD (1920x960 -> 960x480) MP4+GIF: Dense E8 Superblocks (4.625 / 3.625 / 2.625 bpw)
on Real Gemma-4-26B-A4B (AMD Radeon iGPU 5.93x vs RTX 5060 Ti 1,255 GB/s + 30-Layer Cascade)."""
import csv, ctypes, pathlib, subprocess

gdi32, user32 = ctypes.windll.gdi32, ctypes.windll.user32
W, H, OW, OH, FPS, FRAMES = 1920, 960, 960, 480, 30, 150

class BIH(ctypes.Structure):
    _fields_ = [("biSize",ctypes.c_uint32),("biWidth",ctypes.c_int32),("biHeight",ctypes.c_int32),
        ("biPlanes",ctypes.c_uint16),("biBitCount",ctypes.c_uint16),("biCompression",ctypes.c_uint32),
        ("biSizeImage",ctypes.c_uint32),("biXPelsPerMeter",ctypes.c_int32),("biYPelsPerMeter",ctypes.c_int32),
        ("biClrUsed",ctypes.c_uint32),("biClrImportant",ctypes.c_uint32)]
class BI(ctypes.Structure): _fields_ = [("bmiHeader",BIH),("bmiColors",ctypes.c_uint32*3)]
class RC(ctypes.Structure): _fields_ = [("left",ctypes.c_long),("top",ctypes.c_long),("right",ctypes.c_long),("bottom",ctypes.c_long)]

def rgb(r,g,b): return (b<<16)|(g<<8)|r
def mf(h,w=400,n="Segoe UI"): return gdi32.CreateFontW(-h,0,0,0,w,0,0,0,0,0,0,5,0,n)
def txt(hdc,x,y,t,f,c): gdi32.SelectObject(hdc,f); gdi32.SetTextColor(hdc,c); gdi32.SetBkMode(hdc,1); gdi32.TextOutW(hdc,int(x),int(y),t,len(t))
def rect(hdc,x1,y1,x2,y2,c): br=gdi32.CreateSolidBrush(c); r=RC(int(x1),int(y1),int(x2),int(y2)); user32.FillRect(hdc,ctypes.byref(r),br); gdi32.DeleteObject(br)
def line(hdc,x1,y1,x2,y2,c,w=3): p=gdi32.CreatePen(0,int(w),c); o=gdi32.SelectObject(hdc,p); gdi32.MoveToEx(hdc,int(x1),int(y1),None); gdi32.LineTo(hdc,int(x2),int(y2)); gdi32.SelectObject(hdc,o); gdi32.DeleteObject(p)

def load_cascade(csv_path):
    data = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            m = r["method"]
            data.setdefault(m, []).append((int(r["layer"]), float(r["cascade_cos_sim"]), float(r["cascade_kl_div"])))
    return data

def main():
    root = pathlib.Path(__file__).resolve().parent.parent
    casc = load_cascade(root / "benchmarks" / "results" / "gemma4_30layer_cascade.csv")
    out = root / "figures" / "animations"
    out.mkdir(parents=True, exist_ok=True)
    mp4 = out / "04_dense_bpw_gemma4_amd_igpu_vs_rtx.mp4"
    gif = out / "04_dense_bpw_gemma4_amd_igpu_vs_rtx.gif"

    hs = user32.GetDC(0); hdc = gdi32.CreateCompatibleDC(hs)
    bi = BI(); bi.bmiHeader.biSize=ctypes.sizeof(BIH); bi.bmiHeader.biWidth=W; bi.bmiHeader.biHeight=-H; bi.bmiHeader.biPlanes=1; bi.bmiHeader.biBitCount=32
    bits = ctypes.c_void_p(); hb = gdi32.CreateDIBSection(hdc,ctypes.byref(bi),0,ctypes.byref(bits),None,0); gdi32.SelectObject(hdc,hb)
    ft, fs, fl, fm, fbig = mf(38,700), mf(25,600), mf(21,400), mf(21,600,"Consolas"), mf(28,700,"Consolas")
    bg, pn, bd = rgb(11,16,28), rgb(18,26,44), rgb(48,64,96)
    c_wh, c_cy, c_gn, c_gd, c_rd, c_mu = rgb(245,248,255), rgb(0,229,255), rgb(0,230,118), rgb(255,193,7), rgb(255,82,82), rgb(148,163,184)

    ff = subprocess.Popen([
        "ffmpeg","-y","-f","rawvideo","-pix_fmt","bgra","-s",f"{W}x{H}","-r",str(FPS),"-i","-",
        "-vf",f"scale={OW}:{OH}:flags=lanczos","-c:v","libx264","-pix_fmt","yuv420p","-crf","17",str(mp4)
    ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    bars = [
        ("FP32 Baseline (32.0 bpw)", 1.00, c_mu, "1.00x | 14 GB/s AMD iGPU | 394 GB/s RTX"),
        ("RTX 5060 Ti E8 4.625 bpw (6.9x)", 3.19, c_gd, "3.19x | 1,255 GB/s eff | KL -39.7%"),
        ("AMD iGPU E8 4.625 bpw (6.9x)", 5.35, c_gn, "5.35x | 74 GB/s eff | KL -46.4%"),
        ("AMD iGPU E8 2.625 bpw (12.2x)", 5.93, c_cy, "5.93x | 82 GB/s eff | 0 B LUT, 0 NaN"),
    ]

    for fr in range(FRAMES):
        rect(hdc, 0, 0, W, H, bg)
        # Header
        txt(hdc, 48, 28, "Dense E8 Superblocks (4.625 / 3.625 / 2.625 bpw) — Real Gemma-4-26B-A4B", ft, c_wh)
        txt(hdc, 48, 78, "0 B LUT  |  Pure Vulkan 1.4 Compute (No CUDA)  |  27 Lean 4 Proofs (0 sorry)  |  0 NaN", fs, c_cy)

        # Left Panel: Multi-GPU Real Speedup vs FP32
        lx1, ly1, lx2, ly2 = 48, 130, 930, 880
        rect(hdc, lx1, ly1, lx2, ly2, pn)
        line(hdc, lx1, ly1, lx2, ly1, bd, 2); line(hdc, lx1, ly2, lx2, ly2, bd, 2)
        line(hdc, lx1, ly1, lx1, ly2, bd, 2); line(hdc, lx2, ly1, lx2, ly2, bd, 2)
        txt(hdc, lx1+28, ly1+24, "Measured Vulkan 1.4 Speedup vs FP32", fs, c_wh)
        txt(hdc, lx1+28, ly1+58, "Real blk.29.attn_output (2816 x 8192 = 23.1M Q8_0 weights)", fl, c_mu)

        t_b = min(1.0, fr / 48.0)
        ease = 1.0 - (1.0 - t_b) ** 3
        max_w = 780
        for idx, (lbl, spd, col, detail) in enumerate(bars):
            y0 = ly1 + 135 + idx * 145
            txt(hdc, lx1+32, y0, lbl, fm, c_wh)
            # Track
            rect(hdc, lx1+32, y0+34, lx1+32+max_w, y0+86, rgb(12,18,32))
            bw = int((spd / 6.3) * max_w * ease)
            rect(hdc, lx1+32, y0+34, lx1+32+max(8, bw), y0+86, col)
            txt(hdc, lx1+42, y0+94, detail if t_b > 0.65 else f"{spd*ease:.2f}x", fl, col)

        txt(hdc, lx1+32, ly2-62, "Zero lookup tables: 2xFP16 scales + 8-bit coset mask per 64 weights", fl, c_mu)

        # Right Panel: 30-Layer Deep Residual Cascade
        rx1, ry1, rx2, ry2 = 970, 130, 1872, 880
        rect(hdc, rx1, ry1, rx2, ry2, pn)
        line(hdc, rx1, ry1, rx2, ry1, bd, 2); line(hdc, rx1, ry2, rx2, ry2, bd, 2)
        line(hdc, rx1, ry1, rx1, ry2, bd, 2); line(hdc, rx2, ry1, rx2, ry2, bd, 2)
        txt(hdc, rx1+28, ry1+24, "30-Layer Real Gemma-4 Residual Cascade (blk.0 -> blk.29)", fs, c_wh)
        txt(hdc, rx1+28, ry1+58, "Cumulative Hidden-State Cosine Similarity (higher = less drift)", fl, c_mu)

        # Plot area
        px1, py1, px2, py2 = rx1+90, ry1+125, rx2-40, ry2-160
        rect(hdc, px1, py1, px2, py2, rgb(12,18,32))
        for gv in (0.70, 0.80, 0.90, 1.00):
            gy = int(py2 - (gv - 0.68) / (1.01 - 0.68) * (py2 - py1))
            line(hdc, px1, gy, px2, gy, rgb(32,44,68), 1)
            txt(hdc, px1-68, gy-12, f"{gv:.2f}", fl, c_mu)
        for lx in (0, 10, 20, 29):
            gx = int(px1 + (lx / 29.0) * (px2 - px1))
            line(hdc, gx, py1, gx, py2, rgb(32,44,68), 1)
            txt(hdc, gx-14, py2+10, f"L{lx}", fl, c_mu)

        k = max(2, min(30, int(2 + (fr / 85.0) * 29)))
        series = [
            ("E8-3.625bpw", c_gn, 4),
            ("Q3_0-3.50bpw", rgb(134,239,172), 2),
            ("E8-2.625bpw", c_cy, 5),
            ("Q2_0-2.50bpw", c_rd, 3),
        ]
        for mname, col, w in series:
            pts = casc[mname][:k]
            for i in range(len(pts)-1):
                l0, c0, _ = pts[i]
                l1, c1, _ = pts[i+1]
                x0 = px1 + (l0 / 29.0) * (px2 - px1)
                y0 = py2 - (c0 - 0.68) / (1.01 - 0.68) * (py2 - py1)
                x1 = px1 + (l1 / 29.0) * (px2 - px1)
                y1 = py2 - (c1 - 0.68) / (1.01 - 0.68) * (py2 - py1)
                line(hdc, x0, y0, x1, y1, col, w)

        # Legend & live readout
        ly = ry2 - 118
        txt(hdc, rx1+36, ly,     "--- E8 3.625 bpw (Cos 0.951, KL -10.4%)", fm, c_gn)
        txt(hdc, rx1+470, ly,    "--- Q3_0 3.50 bpw (Cos 0.944)", fm, rgb(134,239,172))
        txt(hdc, rx1+36, ly+36,  "--- E8 2.625 bpw (Cos 0.771, KL -20.6%)", fm, c_cy)
        txt(hdc, rx1+470, ly+36, "--- Q2_0 2.50 bpw (Cos 0.704)", fm, c_rd)
        txt(hdc, rx1+36, ly+76,  f"Active Depth: blk.{k-1:02d} / blk.29  |  30L-Mean 2-bit KL: -24.9% lower than Q2_0", fl, c_gd)

        # Footer
        txt(hdc, 48, 904, "github.com/airoman/dipolar-e8-llm  |  Reproduce: python dipolar_llm.py bench-ollama", fl, c_mu)

        ff.stdin.write(ctypes.string_at(bits.value, W*H*4))

    ff.stdin.close(); ff.wait()
    gdi32.DeleteObject(hb); gdi32.DeleteDC(hdc); user32.ReleaseDC(0, hs)

    # Generate palette-optimized GIF
    pal = out / "_tmp_pal4.png"
    subprocess.run(["ffmpeg","-y","-i",str(mp4),"-vf","fps=18,scale=960:-1:flags=lanczos,palettegen=stats_mode=diff",str(pal)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["ffmpeg","-y","-i",str(mp4),"-i",str(pal),"-lavfi","fps=18,scale=960:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",str(gif)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pal.unlink(missing_ok=True)
    print(f"Rendered HD MP4 ({mp4.stat().st_size//1024} KB) & GIF ({gif.stat().st_size//1024} KB)")

if __name__ == "__main__":
    main()
