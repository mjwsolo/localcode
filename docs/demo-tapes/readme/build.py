"""Build the README demo from real recordings.

Inputs (made by record.sh): TAKE/ = VHS frames of the real LocalCode take (frame-text-*.png + frame-cursor-*.png,
30 fps), VIEW/ = Playwright frames of the page the agent built (f-*.png, 30 fps, same size), cut.json = which
source seconds to show, at what speed, with which caption. Output: an MP4 (1920x1080) and a GIF for the README.

Nothing here draws the product: every window shows recorded pixels. The only drawn parts are the stage,
the window frame, captions, the speed pill and the two title cards.

Usage: python3 build.py cut.json TAKE VIEW OUT.mp4 [OUT.gif]
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
LOGO_SVG = next((p for p in (HERE / "lockup-dark.svg", HERE.parents[1] / "assets/logo/lockup-dark.svg") if p.exists()), None)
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
    """Blue-violet wallpaper: navy corner, a bright blue band and violet light, like the Lumae demo look."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = x / W, y / H
    band = (u * 0.55 - v * 0.95 + 0.32)          # diagonal from bottom-left to top-right
    glow = np.exp(-(band ** 2) / 0.018)
    violet = np.exp(-(((u - 0.62) ** 2) / 0.10 + ((v - 0.10) ** 2) / 0.14))
    navy = np.array([14, 22, 64], np.float32)
    blue = np.array([96, 140, 255], np.float32)
    vio = np.array([150, 110, 235], np.float32)
    deep = np.array([52, 34, 110], np.float32)
    top = clamp_arr(v * 0 + (u * 0.9 + (1 - v) * 0.6 - 0.55))
    img = navy + (deep - navy) * top[..., None]
    img = img + (blue - img) * (glow[..., None] * 0.85)
    img = img + (vio - img) * (violet[..., None] * 0.55 * (1 - glow[..., None] * 0.5))
    shade = 1 - 0.35 * clamp_arr((1 - u) * 0.6 + v * 0.6 - 0.6)
    img = img * shade[..., None]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB").filter(ImageFilter.GaussianBlur(6))


def clamp_arr(a):
    return np.clip(a, 0, 1)


# ---------------------------------------------------------------- window

SRC_W, SRC_H = 1520, 882          # VHS frame size of the take; the page is filmed at the same size (one window size)
BAR = 52                          # drawn title bar height, source pixels
SCALE = 0.90
WIN_W, WIN_H = round(SRC_W * SCALE), round((SRC_H + BAR) * SCALE)
WIN_X, WIN_Y = (W - WIN_W) // 2, 34
RADIUS = 18
VIEW_DSF = 1.75                   # film_page.py device scale factor


@lru_cache(maxsize=4)
def chrome(kind: str, title: str):
    """Title bar for a terminal or a browser window, drawn at source size."""
    bar = Image.new("RGB", (SRC_W, BAR), (32, 35, 40) if kind == "term" else (40, 43, 48))
    d = ImageDraw.Draw(bar)
    for i, c in enumerate([(255, 95, 87), (254, 188, 46), (40, 200, 64)]):
        cx = 26 + i * 28
        d.ellipse([cx - 9, BAR // 2 - 9, cx + 9, BAR // 2 + 9], fill=c)
    if kind == "term":
        f = font(22, weight="Medium")
        tw = d.textlength(title, font=f)
        d.text(((SRC_W - tw) / 2, BAR / 2), title, font=f, fill=(190, 196, 204), anchor="lm")
    else:
        pw = 620
        x0 = (SRC_W - pw) // 2
        d.rounded_rectangle([x0, 10, x0 + pw, BAR - 10], radius=9, fill=(24, 26, 30))
        f = font(20, weight="Regular")
        d.text((SRC_W / 2, BAR / 2), title, font=f, fill=(200, 205, 212), anchor="mm")
    d.line([0, BAR - 1, SRC_W, BAR - 1], fill=(18, 20, 23))
    return bar


@lru_cache(maxsize=1)
def window_mask():
    m = Image.new("L", (WIN_W, WIN_H), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, WIN_W - 1, WIN_H - 1], radius=RADIUS, fill=255)
    return m


@lru_cache(maxsize=1)
def shadow():
    pad = 80
    s = Image.new("L", (WIN_W + 2 * pad, WIN_H + 2 * pad), 0)
    ImageDraw.Draw(s).rounded_rectangle([pad, pad + 14, pad + WIN_W, pad + WIN_H + 14], radius=RADIUS, fill=120)
    return s.filter(ImageFilter.GaussianBlur(26)), pad


def window(content: Image.Image, kind: str, title: str) -> Image.Image:
    full = Image.new("RGB", (SRC_W, SRC_H + BAR))
    full.paste(chrome(kind, title), (0, 0))
    full.paste(content, (0, BAR))
    return full.resize((WIN_W, WIN_H), Image.LANCZOS)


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
        return a.convert("RGB")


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
        if im.size != (SRC_W, SRC_H):
            im = im.resize((SRC_W, SRC_H), Image.LANCZOS)
        if i < len(self.ptr) and self.ptr[i][0] is not None:
            draw_pointer(im, *self.ptr[i], sx=VIEW_DSF)
        return im


def draw_pointer(im, x, y, down, sx=1.0):
    """macOS-style arrow at the position Playwright moved the real mouse to."""
    x, y = x * sx, y * sx
    k = 1.25 * (1 - 0.12 * down)
    pts = [(0, 0), (0, 26), (6.5, 20), (11, 30), (15, 28), (10.5, 18.5), (19, 18.5)]
    pts = [(x + px * k, y + py * k) for px, py in pts]
    d = ImageDraw.Draw(im)
    if down > 0:
        r = 22 + 10 * (1 - down)
        d.ellipse([x - r, y - r, x + r, y + r], outline=(91, 134, 255), width=3)
    d.polygon(pts, fill=(0, 0, 0), outline=(255, 255, 255))
    d.line(pts + [pts[0]], fill=(255, 255, 255), width=2)


# ---------------------------------------------------------------- overlays

def caption(img: Image.Image, text: str, alpha: float):
    if not text or alpha <= 0:
        return
    f = font(40, weight="Semibold")
    d0 = ImageDraw.Draw(img)
    tw = d0.textlength(text, font=f)
    pw, ph = tw + 64, 76
    x0, y0 = (W - pw) / 2, WIN_Y + WIN_H + (H - WIN_Y - WIN_H - ph) / 2 + 4
    lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    d.rounded_rectangle([x0, y0, x0 + pw, y0 + ph], radius=ph / 2, fill=(8, 10, 20, int(170 * alpha)))
    d.text((W / 2, y0 + ph / 2), text, font=f, fill=WHITE + (int(255 * alpha),), anchor="mm")
    img.paste(Image.alpha_composite(img.convert("RGBA"), lay).convert("RGB"))


def pill(img: Image.Image, text: str, alpha: float):
    if alpha <= 0:
        return
    f = font(28, weight="Bold")
    d0 = ImageDraw.Draw(img)
    tw = d0.textlength(text, font=f)
    pw, ph = tw + 40, 50
    x1, y0 = WIN_X + WIN_W - 22, WIN_Y + int(BAR * SCALE) + 20
    lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    d.rounded_rectangle([x1 - pw, y0, x1, y0 + ph], radius=ph / 2, fill=BLUE + (int(235 * alpha),))
    d.text((x1 - pw / 2, y0 + ph / 2), text, font=f, fill=(255, 255, 255, int(255 * alpha)), anchor="mm")
    img.paste(Image.alpha_composite(img.convert("RGBA"), lay).convert("RGB"))


# ---------------------------------------------------------------- cards

@lru_cache(maxsize=1)
def lockup():
    """The localcode lockup from docs/assets/logo/lockup-dark.svg, background removed, rendered at 4x."""
    import re
    from io import BytesIO

    from playwright.sync_api import sync_playwright
    svg = LOGO_SVG.read_text()
    svg = re.sub(r'<rect width="502" height="190"[^>]*/>', "", svg)
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 502, "height": 190}, device_scale_factor=4)
        pg.set_content(f"<html><body style='margin:0;background:transparent'>{svg}</body></html>")
        png = pg.locator("svg").screenshot(omit_background=True)
        b.close()
    im = Image.open(BytesIO(png)).convert("RGBA")
    return im.crop(im.getbbox())


def card(t: float, dur: float, lines: list[tuple[str, int, tuple, str]], logo_h: int, cmd: str | None = None):
    img = stage().copy()
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    items = []
    lg = lockup()
    lw = round(lg.width * logo_h / lg.height)
    items.append(("img", lg.resize((lw, logo_h), Image.LANCZOS), logo_h))
    for text, size, col, weight in lines:
        items.append(("text", (text, size, col, weight), size + 18))
    if cmd:
        items.append(("cmd", cmd, 92))
    gap = 36
    total = sum(h for _, _, h in items) + gap * (len(items) - 1)
    y = (H - total) / 2
    out = 1 - ease((t - (dur - 0.35)) / 0.35) if dur else 1
    for k, (kind, obj, h) in enumerate(items):
        a = ease_out((t - 0.12 * k) / 0.5) * out
        dy = (1 - ease_out((t - 0.12 * k) / 0.6)) * 26
        if a <= 0:
            y += h + gap
            continue
        if kind == "img":
            im = obj.copy()
            im.putalpha(im.getchannel("A").point(lambda v: int(v * a)))
            lay.alpha_composite(im, (int((W - im.width) / 2), int(y + dy)))
        elif kind == "text":
            text, size, col, weight = obj
            d = ImageDraw.Draw(lay)
            d.text((W / 2, y + dy + h / 2), text, font=font(size, weight=weight), fill=col + (int(255 * a),), anchor="mm")
        else:
            d = ImageDraw.Draw(lay)
            f = font(40, mono=True, weight="Medium")
            tw = d.textlength(obj, font=f)
            x0 = (W - tw - 80) / 2
            d.rounded_rectangle([x0, y + dy, x0 + tw + 80, y + dy + h], radius=18, fill=(10, 12, 24, int(200 * a)),
                                outline=(255, 255, 255, int(60 * a)), width=2)
            d.text((W / 2, y + dy + h / 2), obj, font=f, fill=WHITE + (int(255 * a),), anchor="mm")
        y += h + gap
    img.paste(Image.alpha_composite(img.convert("RGBA"), lay).convert("RGB"))
    return img


# ---------------------------------------------------------------- timeline

def build(cut, take: Take, view: View):
    """cut: list of shots. card: {"card": "intro"|"outro", "dur": s}. clip: {"src": "take"|"view", "from": s, "to": s,
    "speed": x, "caption": str, "title": str}. Consecutive clips of the same caption keep it on screen."""
    frames = []
    for si, shot in enumerate(cut):
        if "card" in shot:
            n = round(shot["dur"] * FPS)
            for i in range(n):
                frames.append(("card", shot, i / FPS))
            continue
        src = take if shot["src"] == "take" else view
        n = round((shot["to"] - shot["from"]) / shot["speed"] * FPS)
        for i in range(n):
            s = shot["from"] + i / FPS * shot["speed"]
            frames.append(("clip", shot, s))
    return frames


def render(frames, take, view, out_mp4):
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4)], stdin=subprocess.PIPE)
    sh, pad = shadow()
    # caption fade: tied to caption changes across consecutive clip frames
    caps = [f[1].get("caption", "") if f[0] == "clip" else None for f in frames]
    prev = last = None
    since = XF = 9
    for k, (kind, shot, s) in enumerate(frames):
        if kind == "card":
            if shot["card"] == "intro":
                img = card(s, shot["dur"], [
                    ("A coding agent that runs on your Mac.", 64, WHITE, "Bold"),
                    ("Real model. Real task. No cloud.", 40, (200, 212, 255), "Medium")], 120)
            else:
                img = card(s, 0, [("Agentic coding. Local models. On your Mac.", 56, WHITE, "Bold")], 130,
                           cmd="uv tool install localcode")
        else:
            src = take if shot["src"] == "take" else view
            fr = src.frame(round(s * FPS) + (1 if shot["src"] == "take" else 0))
            base = stage().convert("RGBA")
            shadow_rgba = Image.new("RGBA", sh.size, (0, 0, 20, 0))
            shadow_rgba.putalpha(sh)
            base.alpha_composite(shadow_rgba, (WIN_X - pad, WIN_Y - pad))
            img = base.convert("RGB")
            win = window(fr, "term" if shot["src"] == "take" else "web", shot.get("title", ""))
            img.paste(win, (WIN_X, WIN_Y), window_mask())
            # caption alpha: fade in over 0.3 s after it appears, fade out 0.25 s before it changes
            c = caps[k]
            j0 = k
            while j0 > 0 and caps[j0 - 1] == c:
                j0 -= 1
            j1 = k
            while j1 < len(caps) - 1 and caps[j1 + 1] == c:
                j1 += 1
            a = min(clamp((k - j0) / (0.3 * FPS)), clamp((j1 - k) / (0.25 * FPS)))
            caption(img, c, a)
            if shot["speed"] >= 2.5:
                pill(img, f"{shot['speed']:g}x speed", 1.0)
        # crossfade from the previous shot's last frame over XF frames
        if k > 0 and frames[k - 1][1] is not shot:
            last, since = prev, 0
        if last is not None and since < XF:
            img = Image.blend(last, img, ease((since + 1) / XF))
            since += 1
        prev = img
        ff.stdin.write(img.tobytes())
    ff.stdin.close()
    ff.wait()


def gif(mp4: Path, out: Path, width=960, fps=15):
    pal = out.with_suffix(".pal.png")
    vf = f"fps={fps},scale={width}:-1:flags=lanczos"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp4), "-vf", f"{vf},palettegen=max_colors=160:stats_mode=diff",
                    str(pal)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp4), "-i", str(pal), "-lavfi",
                    f"{vf}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", "-loop", "0",
                    str(out)], check=True)
    pal.unlink()


if __name__ == "__main__":
    cut = json.loads(Path(sys.argv[1]).read_text())
    take, view = Take(Path(sys.argv[2])), View(Path(sys.argv[3]))
    out = Path(sys.argv[4])
    fr = build(cut, take, view)
    print(f"{len(fr)} frames, {len(fr) / FPS:.1f} s")
    render(fr, take, view, out)
    if len(sys.argv) > 5:
        gif(out, Path(sys.argv[5]))
