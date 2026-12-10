#!/usr/bin/env python3
"""Render HD (1920x960 -> 960x480) MP4+GIF: Llama-3-8B Fused FWHT-8 + E8-4bit GEMV (GDDR7 511.8 GB/s, 4.27x)."""
import ctypes, math, pathlib, subprocess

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
def line(hdc,x1,y1,x2,y2,c,w=2): p=gdi32.CreatePen(0,int(w),c); o=gdi32.SelectObject(hdc,p); gdi32.MoveToEx(hdc,int(x1),int(y1),None); gdi32.LineTo(hdc,int(x2),int(y2)); gdi32.SelectObject(hdc,o); gdi32.DeleteObject(p)

def main():
    out = pathlib.Path(__file__).resolve().parent.parent / "figures" / "animations"
    out.mkdir(parents=True, exist_ok=True)
    mp4, gif = out / "03_llama3_e8_gemv_gddr7_benchmark.mp4", out / "03_llama3_e8_gemv_gddr7_benchmark.gif"
    hs = user32.GetDC(0); hdc = gdi32.CreateCompatibleDC(hs)
    bi = BI(); bi.bmiHeader.biSize=ctypes.sizeof(BIH); bi.bmiHeader.biWidth=W; bi.bmiHeader.biHeight=-H; bi.bmiHeader.biPlanes=1; bi.bmiHeader.biBitCount=32
    bits = ctypes.c_void_p(); hb = gdi32.CreateDIBSection(hdc,ctypes.byref(bi),0,ctypes.byref(bits),None,0); gdi32.SelectObject(hdc,hb)
    ft, fs, fl, fm = mf(38,700), mf(25,600), mf(21,400), mf(21,600,"Consolas")
    bg, pn, bd = rgb(12,16,26), rgb(20,26,40), rgb(48,62,92)
    wh, mu, cy, te, am, gr, rd = rgb(238,242,250), rgb(148,163,184), rgb(56,189,248), rgb(45,212,191), rgb(251,191,36), rgb(74,222,128), rgb(248,113,113)

    proc = subprocess.Popen(["ffmpeg","-y","-f","rawvideo","-pix_fmt","bgra","-s",f"{W}x{H}","-r",str(FPS),"-i","-",
        "-vf",f"scale={OW}:{OH}:flags=lanczos","-c:v","libx264","-crf","17","-pix_fmt","yuv420p",str(mp4)], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    rows = [
        ("RTX 5060 Ti (GDDR7) | Attn 4096x4096", 4.27, 7.0, cy, "0.131 ms vs 0.559 ms FP32 | 511.8 GB/s eff | CosSim 0.99690"),
        ("RTX 5060 Ti (GDDR7) | FFN 14336x4096", 3.60, 7.0, te, "0.512 ms vs 1.840 ms FP32 | 458.8 GB/s eff | CosSim 0.99697"),
        ("AMD Radeon (iGPU)   | Attn 4096x4096", 6.79, 7.0, am, "16.19 ms vs 109.95 ms FP32 | 0 B LUT | 0 NaN"),
    ]
    for fi in range(FRAMES):
        ease = 1.0 - (1.0 - min(1.0, fi/45.0))**3
        rect(hdc,0,0,W,H,bg)
        txt(hdc,44,24,"Llama-3-8B Fused FWHT-8 + 4-Bit E8 GEMV (0 B LUT, GDDR7 511.8 GB/s)",ft,wh)
        txt(hdc,44,70,"4.27x RTX 5060 Ti | 6.79x AMD iGPU | -6.6% Lower Error vs Scalar INT4 (6-sigma Outliers) | 22 Lean 4 Proofs",fs,cy)

        # Left: Speedup bars
        lx1,ly1,lx2,ly2 = 44,118,944,900
        rect(hdc,lx1,ly1,lx2,ly2,pn)
        for a,b,c,d in [(lx1,ly1,lx2,ly1),(lx1,ly2,lx2,ly2),(lx1,ly1,lx1,ly2),(lx2,ly1,lx2,ly2)]: line(hdc,a,b,c,d,bd,2)
        txt(hdc,lx1+24,ly1+18,"Real Vulkan 1.4 DEVICE_LOCAL Speedup vs FP32 GEMV",fs,te)
        y = ly1+95
        for lbl, spd, mx, col, det in rows:
            txt(hdc,lx1+28,y,lbl,fl,wh)
            bw = int((spd/mx)*680*ease)
            rect(hdc,lx1+28,y+34,lx1+28+max(bw,6),y+74,col)
            txt(hdc,lx1+42+bw,y+40,f"{spd*ease:.2f}x",fm,wh)
            txt(hdc,lx1+28,y+84,det,fm,mu)
            y += 165
        line(hdc,lx1+24,ly1+620,lx2-24,ly1+620,bd,2)
        txt(hdc,lx1+28,ly1+642,"Zero Lookup Table (0 B LUT) — In-Register Conway-Sloane O(8)",fs,gr)
        txt(hdc,lx1+28,ly1+682,"Half-integer coset flag encoded in sign bit of scale (0 extra bytes)",fm,wh)
        txt(hdc,lx1+28,ly1+716,"Fused branchless Dipolar RMSNorm + Rational Cayley RoPE (0 trig)",fm,cy)

        # Right: Outlier error comparison & Lean 4 certificates
        rx1,ry1,rx2,ry2 = 976,118,1876,900
        rect(hdc,rx1,ry1,rx2,ry2,pn)
        for a,b,c,d in [(rx1,ry1,rx2,ry1),(rx1,ry2,rx2,ry2),(rx1,ry1,rx1,ry2),(rx2,ry1,rx2,ry2)]: line(hdc,a,b,c,d,bd,2)
        txt(hdc,rx1+24,ry1+18,"Outlier Resilience (1% 6-sigma LLM Weights): E8 vs Scalar INT4",fs,am)
        comp = [
            ("Attn 4096x4096 — Scalar INT4 RelErr", 0.0808, rd),
            ("Attn 4096x4096 — FWHT-8 + E8 (-5.5%)", 0.0764, cy),
            ("FFN 14336x4096 — Scalar INT4 RelErr", 0.0893, rd),
            ("FFN 14336x4096 — FWHT-8 + E8 (-6.6%)", 0.0834, gr),
        ]
        y = ry1+85
        for lbl, err, col in comp:
            txt(hdc,rx1+28,y,lbl,fl,wh)
            bw = int((err/0.10)*660*ease)
            rect(hdc,rx1+28,y+32,rx1+28+max(bw,6),y+62,col)
            txt(hdc,rx1+42+bw,y+34,f"{err*ease:.4f}",fm,wh)
            y += 96
        line(hdc,rx1+24,ry1+495,rx2-24,ry1+495,bd,2)
        txt(hdc,rx1+28,ry1+515,"22 Machine-Verified Lean 4 Certificates (3 Modules, 0 sorry):",fs,gr)
        txt(hdc,rx1+28,ry1+556,"1. Covering Radius: R_cov^2(E8) = 1 < 2 = R_cov^2(Z^8) [2x tighter]",fm,cy)
        txt(hdc,rx1+28,ry1+590,"2. RoPE Exact Norm Preservation & Rational Cayley c^2+s^2 = 1",fm,wh)
        txt(hdc,rx1+28,ry1+624,"3. FWHT Orthogonal Energy Scaling & Softmax Shift Invariance",fm,te)
        txt(hdc,rx1+28,ry1+658,"4. Analytical HasDerivAt of Dipolar RMSNorm (0 NaN gradient)",fm,am)
        txt(hdc,rx1+28,ry1+692,"5. 5 SAT/LRAT bv_decide Proofs: 8x4-bit packing & KV-cache bounds",fm,gr)

        proc.stdin.write(ctypes.string_at(bits.value, W*H*4))
    proc.stdin.close(); proc.wait()
    pal = out / "_p3.png"
    subprocess.run(["ffmpeg","-y","-i",str(mp4),"-vf","fps=20,scale=960:480:flags=lanczos,palettegen=max_colors=240",str(pal)], check=True, stderr=subprocess.DEVNULL)
    subprocess.run(["ffmpeg","-y","-i",str(mp4),"-i",str(pal),"-lavfi","fps=20,scale=960:480:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",str(gif)], check=True, stderr=subprocess.DEVNULL)
    pal.unlink(missing_ok=True); gdi32.DeleteObject(hb); gdi32.DeleteDC(hdc); user32.ReleaseDC(0,hs)
    print(f"Rendered {mp4.name} ({mp4.stat().st_size//1024} KB) and {gif.name} ({gif.stat().st_size//1024} KB)")

if __name__ == "__main__": main()
