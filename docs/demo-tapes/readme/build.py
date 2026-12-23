"""Build the README demo from real recordings.

Inputs (made by record.sh, record_picker.sh and film_page.py): PICK/ = VHS frames of the real model picker, TAKE/ = VHS frames of the real LocalCode take (frame-text-*.png and
frame-cursor-*.png, 30 fps), VIEW/ = Playwright frames of the page the agent built (f-*.png, 30 fps, same size),
cut.json = which source seconds to show, at what speed, with which caption and mascot pose.
Output: an MP4 (1920x1080) and a GIF (1280x720, exactly 2/3, same aspect) for the README.

Nothing here draws the product. Every window shows recorded pixels, pasted 1:1 (no scaling, no crop).
The only drawn parts are the wallpaper, the window frame, captions, the speed label, the mascot and the cards.

Usage: python3 build.py cut.json PICK TAKE VIEW OUT.mp4 [OUT.gif]
"""
from __future__ import annotations

import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import mascot

HERE = Path(__file__).resolve().parent
W, H, FPS = 1920, 1080, 30
SANS = "/System/Library/Fonts/SFNS.ttf"
MONO = "/System/Library/Fonts/SFNSMono.ttf"
WHITE = (245, 247, 248)
BLUE = (91, 134, 255)


@lru_cache(maxsize=32)
def font(size, mono=False, weight="Semibold"):
    f = ImageFont.truetype(MONO if mono else SANS, size)
    try:
        f.set_variation_by_name(weight)
    except Exception:  # noqa: BLE001
        pass
    return f


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(x):
    x = clamp(x)
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def ease_out(x):
    return 1 - (1 - clamp(x)) ** 3


# ---------------------------------------------------------------- stage

@lru_cache(maxsize=1)
def stage():
    """Blue-violet wallpaper: navy corner, a bright blue band and violet light (the Lumae v4 look)."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = x / W, y / H
    glow = np.exp(-((u * 0.55 - v * 0.95 + 0.32) ** 2) / 0.018)
    violet = np.exp(-(((u - 0.62) ** 2) / 0.10 + ((v - 0.10) ** 2) / 0.14))
    navy, blue = np.array([14, 22, 64], np.float32), np.array([96, 140, 255], np.float32)
    vio, deep = np.array([150, 110, 235], np.float32), np.array([52, 34, 110], np.float32)
    top = np.clip(u * 0.9 + (1 - v) * 0.6 - 0.55, 0, 1)
    img = navy + (deep - navy) * top[..., None]
    img = img + (blue - img) * (glow[..., None] * 0.85)
    img = img + (vio - img) * (violet[..., None] * 0.55 * (1 - glow[..., None] * 0.5))
    img = img * (1 - 0.35 * np.clip((1 - u) * 0.6 + v * 0.6 - 0.6, 0, 1))[..., None]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB").filter(ImageFilter.GaussianBlur(6))


# ---------------------------------------------------------------- window (1:1)

SRC_W, SRC_H = 1484, 840          # VHS frame of the take; the page is filmed at the same size at 100 %
BAR = 44                          # drawn title bar
WIN_W, WIN_H = SRC_W, SRC_H + BAR
WIN_X, WIN_Y = (W - WIN_W) // 2, 34
RADIUS = 14
CAP_Y = WIN_Y + WIN_H + (H - WIN_Y - WIN_H) // 2     # caption row centre


@lru_cache(maxsize=4)
def chrome(kind: str, title: str):
    bar = Image.new("RGB", (SRC_W, BAR), (36, 39, 45))
    d = ImageDraw.Draw(bar)
    for i, c in enumerate([(255, 95, 87), (254, 188, 46), (40, 200, 64)]):
        cx = 22 + i * 24
        d.ellipse([cx - 7, BAR // 2 - 7, cx + 7, BAR // 2 + 7], fill=c)
    if kind == "term":
        d.text((SRC_W / 2, BAR / 2), title, font=font(17, weight="Medium"), fill=(196, 201, 208), anchor="mm")
    else:
        pw, x0 = 560, (SRC_W - 560) // 2
        d.rounded_rectangle([x0, 8, x0 + pw, BAR - 8], radius=8, fill=(26, 28, 33))
        d.text((SRC_W / 2, BAR / 2), title, font=font(16, weight="Regular"), fill=(206, 210, 216), anchor="mm")
    d.line([0, BAR - 1, SRC_W, BAR - 1], fill=(16, 18, 21))
    return bar


@lru_cache(maxsize=1)
def window_mask():
    m = Image.new("L", (WIN_W, WIN_H), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, WIN_W - 1, WIN_H - 1], radius=RADIUS, fill=255)
    return m


@lru_cache(maxsize=1)
def framed_stage():
    """Wallpaper with the window's drop shadow, shared by every window shot."""
    pad = 70
    s = Image.new("L", (WIN_W + 2 * pad, WIN_H + 2 * pad), 0)
    ImageDraw.Draw(s).rounded_rectangle([pad, pad + 12, pad + WIN_W, pad + WIN_H + 12], radius=RADIUS, fill=130)
    s = s.filter(ImageFilter.GaussianBlur(24))
    base = stage().convert("RGBA")
    sh = Image.new("RGBA", s.size, (0, 0, 20, 0))
    sh.putalpha(s)
    base.alpha_composite(sh, (WIN_X - pad, WIN_Y - pad))
    return base.convert("RGB")


def window(img, content, kind, title):
    full = Image.new("RGB", (WIN_W, WIN_H))
    full.paste(chrome(kind, title), (0, 0))
    full.paste(content, (0, BAR))
    img.paste(full, (WIN_X, WIN_Y), window_mask())


# ---------------------------------------------------------------- sources

class Take:
    def __init__(self, d: Path):
        self.d = d
        self.n = len(list(d.glob("frame-text-*.png")))

    @lru_cache(maxsize=8)
    def frame(self, i: int) -> Image.Image:
        i = max(1, min(self.n, i))
        a = Image.open(self.d / f"frame-text-{i:05d}.png").convert("RGBA")
        c = self.d / f"frame-cursor-{i:05d}.png"
        if c.exists():
            a.alpha_composite(Image.open(c).convert("RGBA"))
        a = a.convert("RGB")
        if a.size != (SRC_W, SRC_H):     # a font size whose cells do not divide the width: pad 1-2 px, never scale
            assert 0 <= SRC_W - a.width <= 4 and a.height == SRC_H, f"take frames are {a.size}, expected {(SRC_W, SRC_H)}"
            full = Image.new("RGB", (SRC_W, SRC_H), a.getpixel((a.width - 1, 0)))
            full.paste(a, (0, 0))
            a = full
        return a


class View:
    def __init__(self, d: Path):
        self.d = d
        self.n = len(list(d.glob("f-*.png")))
        log = d / "log.json"
        self.ptr = json.loads(log.read_text())["pointer"] if log.exists() else []

    @lru_cache(maxsize=8)
    def frame(self, i: int) -> Image.Image:
        i = max(0, min(self.n - 1, i))
        im = Image.open(self.d / f"f-{i:05d}.png").convert("RGB")
        assert im.size == (SRC_W, SRC_H), f"page frames are {im.size}, expected {(SRC_W, SRC_H)}"
        if i < len(self.ptr) and self.ptr[i][0] is not None:
            draw_pointer(im, *self.ptr[i])
        return im


def draw_pointer(im, x, y, down):
    """macOS-style arrow where Playwright moved the real mouse."""
    k = 1.0 - 0.1 * down
    pts = [(x + px * k, y + py * k) for px, py in [(0, 0), (0, 22), (5.5, 17), (9.5, 25.5), (12.5, 24), (8.8, 15.8), (16, 15.8)]]
    d = ImageDraw.Draw(im)
    if down > 0:
        r = 18 + 9 * (1 - down)
        d.ellipse([x - r, y - r, x + r, y + r], outline=BLUE, width=3)
    d.polygon(pts, fill=(0, 0, 0))
    d.line(pts + [pts[0]], fill=(255, 255, 255), width=2)


# ---------------------------------------------------------------- overlays

def overlay(img, draw_fn):
    lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(lay))
    img.paste(Image.alpha_composite(img.convert("RGBA"), lay).convert("RGB"))


def caption(img, text, alpha):
    if not text or alpha <= 0:
        return
    f = font(38, weight="Semibold")

    def fn(d):
        tw = d.textlength(text, font=f)
        pw, ph = tw + 60, 70
        x0, y0 = (W - pw) / 2, CAP_Y - ph / 2
        d.rounded_rectangle([x0, y0, x0 + pw, y0 + ph], radius=ph / 2, fill=(8, 10, 22, int(175 * alpha)))
        d.text((W / 2, CAP_Y), text, font=f, fill=WHITE + (int(255 * alpha),), anchor="mm")
    overlay(img, fn)


def speed_label(img, speed):
    text = f"{speed:g}x speed"
    f = font(26, weight="Bold")

    def fn(d):
        tw = d.textlength(text, font=f)
        pw, ph = tw + 36, 46
        x1 = W - 64
        d.rounded_rectangle([x1 - pw, CAP_Y - ph / 2, x1, CAP_Y + ph / 2], radius=ph / 2, fill=BLUE + (235,))
        d.text((x1 - pw / 2, CAP_Y), text, font=f, fill=(255, 255, 255, 255), anchor="mm")
    overlay(img, fn)


def buddy(img, pose, t):
    """The mascot beside the caption row while the window plays."""
    if pose:
        mascot.draw(img, 122, H - 30, 5, t, pose=pose)


# ---------------------------------------------------------------- cards

def card(t, dur, kind):
    img = stage().convert("RGBA")
    out = 1 - ease((t - (dur - 0.35)) / 0.35)
    a0 = ease_out(t / 0.45) * out
    # mascot: hops in on the intro, waves; cheers on the outro
    unit = 13
    ground = 470 if kind == "intro" else 420
    rise = (1 - ease_out(t / 0.55)) * 120
    pose = ("hop" if t < 0.9 else "wave") if kind == "intro" else ("cheer" if t < 1.6 else "wave")
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    mascot.draw(layer, W / 2, ground + rise, unit, t, pose=pose)
    if a0 < 1:
        layer.putalpha(layer.getchannel("A").point(lambda v: int(v * a0)))
    img.alpha_composite(layer)
    lines = ([("localcode", 112, WHITE, "Bold", 0.25), ("Agentic coding. Local models. On your Mac.", 56, WHITE, "Semibold", 0.4),
              ("Real model. Real task. No cloud.", 36, (205, 216, 255), "Medium", 0.55)] if kind == "intro" else
             [("Agentic coding. Local models. On your Mac.", 58, WHITE, "Bold", 0.25)])
    y = ground + 40
    d = ImageDraw.Draw(img)
    for text, size, col, weight, delay in lines:
        a = ease_out((t - delay) / 0.45) * out
        dy = (1 - ease_out((t - delay) / 0.55)) * 22
        if a > 0:
            d.text((W / 2, y + dy + size / 2), text, font=font(size, weight=weight), fill=col + (int(255 * a),), anchor="mm")
        y += size + 34
    if kind == "outro":
        a = ease_out((t - 0.45) / 0.45)
        f = font(40, mono=True, weight="Medium")
        cmd = "uv tool install localcode"
        tw = d.textlength(cmd, font=f)
        x0, h = (W - tw - 80) / 2, 88
        d.rounded_rectangle([x0, y + 10, x0 + tw + 80, y + 10 + h], radius=18, fill=(10, 12, 24, int(205 * a)),
                            outline=(255, 255, 255, int(60 * a)), width=2)
        d.text((W / 2, y + 10 + h / 2), cmd, font=f, fill=WHITE + (int(255 * a),), anchor="mm")
    return img.convert("RGB")


# ---------------------------------------------------------------- timeline

def build(cut):
    frames = []
    for shot in cut:
        if "card" in shot:
            frames += [("card", shot, i / FPS) for i in range(round(shot["dur"] * FPS))]
        else:
            n = round((shot["to"] - shot["from"]) / shot["speed"] * FPS)
            frames += [("clip", shot, shot["from"] + i / FPS * shot["speed"]) for i in range(n)]
    return frames


def render(frames, sources, out_mp4):
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4)], stdin=subprocess.PIPE)
    caps = [f[1].get("caption") if f[0] == "clip" else None for f in frames]
    prev = last = None
    since = XF = 9
    for k, (kind, shot, s) in enumerate(frames):
        if kind == "card":
            img = card(s, shot["dur"] if shot["card"] == "intro" else 99, shot["card"])
        else:
            term = shot["src"] != "view"
            fr = sources[shot["src"]].frame(round(s * FPS) + (1 if term else 0))
            img = framed_stage().copy()
            window(img, fr, "term" if term else "web", shot.get("title", ""))
            c = caps[k]
            j0 = k
            while j0 > 0 and caps[j0 - 1] == c:
                j0 -= 1
            j1 = k
            while j1 < len(caps) - 1 and caps[j1 + 1] == c:
                j1 += 1
            caption(img, c, min(clamp((k - j0) / (0.3 * FPS)), clamp((j1 - k) / (0.25 * FPS))))
            if shot["speed"] >= 2.5:
                speed_label(img, shot["speed"])
            buddy(img, shot.get("mascot"), k / FPS)
        if k > 0 and frames[k - 1][1] is not shot:
            last, since = prev, 0
        if last is not None and since < XF:
            img = Image.blend(last, img, ease((since + 1) / XF))
            since += 1
        prev = img
        ff.stdin.write(img.tobytes())
    ff.stdin.close()
    ff.wait()


def gif(mp4: Path, out: Path, width=1280, fps=12):
    pal = out.with_suffix(".pal.png")
    vf = f"fps={fps},scale={width}:-1:flags=lanczos"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp4), "-vf", f"{vf},palettegen=max_colors=128:stats_mode=diff",
                    str(pal)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp4), "-i", str(pal), "-lavfi",
                    f"{vf}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle", "-loop", "0",
                    str(out)], check=True)
    pal.unlink()
    subprocess.run(["gifsicle", "-O3", "--lossy=40", "-b", str(out)], check=True)


if __name__ == "__main__":
    cut = json.loads(Path(sys.argv[1]).read_text())
    sources = {"pick": Take(Path(sys.argv[2])), "take": Take(Path(sys.argv[3])), "view": View(Path(sys.argv[4]))}
    out = Path(sys.argv[5])
    fr = build(cut)
    print(f"{len(fr)} frames, {len(fr) / FPS:.1f} s")
    render(fr, sources, out)
    if len(sys.argv) > 6:
        gif(out, Path(sys.argv[6]))
