"""The LocalCode house mark as a pixel mascot: the pentagon house with the
prompt chevron and block cursor as its eyes. It can sprout arms and legs,
walk, wave, type, hop and celebrate. Everything is drawn on a pixel grid and
scaled with nearest-neighbour so it stays crisp at any size."""
from __future__ import annotations

import math
from PIL import Image, ImageDraw

INK = (11, 14, 17)
# palettes: "blue" is the original; "brand" matches the logo (lockup-dark.svg:
# bone #F2F4F5 house and chevron, #8AB4FF cursor block)
PALETTES = {
    "blue": {"body": (91, 134, 255), "limb": (58, 95, 214), "light": (150, 178, 255), "eye": INK, "cursor": INK},
    "outline": {"body": (23, 28, 33), "edge": (242, 244, 245), "limb": (242, 244, 245), "light": (242, 244, 245), "eye": (242, 244, 245), "cursor": (138, 180, 255)},
    "blue-flat": {"body": (91, 134, 255), "limb": (58, 95, 214), "light": (91, 134, 255), "eye": INK, "cursor": INK},
    "brand": {"body": (242, 244, 245), "limb": (176, 184, 192), "light": (255, 255, 255), "eye": INK, "cursor": (138, 180, 255)},
}
PALETTE = "blue"
GREEN = (63, 207, 142)

# grid: 16 wide, body occupies x 2..13 (12 wide), roof rows 0..4, walls to row 11
W, H = 18, 20
BX0, BX1 = 3, 14          # body left/right (inclusive)
ROOF = 5                  # roof rows
BASE = 13                 # first row below body


def body_cells():
    cells = set()
    cx = (BX0 + BX1) / 2
    half = (BX1 - BX0 + 1) / 2
    for y in range(BASE):
        if y < ROOF:
            hw = 1.0 + (half - 1.0) * y / (ROOF - 1)
            for x in range(BX0, BX1 + 1):
                if abs(x + 0.5 - (cx + 0.5)) <= hw:
                    cells.add((x, y))
        else:
            for x in range(BX0, BX1 + 1):
                cells.add((x, y))
    return cells


BODY = body_cells()


def sprite(t: float = 0.0, *, palette: str | None = None, legs: float = 1.0, arms: float = 1.0, pose: str = "idle",
           blink: bool = False, look: int = 0, squash: float = 0.0) -> tuple[Image.Image, int]:
    """One frame as an RGBA grid image (W x H) and the body's vertical bob (grid px).
    legs/arms 0..1 grow the limbs; pose: idle, walk, wave, type, hop, cheer."""
    pal = PALETTES[palette or PALETTE]
    BLUE, BLUE_DK, BLUE_LT, EYE, CUR = pal["body"], pal["limb"], pal["light"], pal["eye"], pal["cursor"]
    img = Image.new("RGBA", (W, H + 4), (0, 0, 0, 0))
    px = img.load()
    bob = 0
    if pose == "walk":
        bob = -1 if math.sin(t * 2 * math.pi * 2.2) > 0 else 0
    elif pose in ("hop", "cheer"):
        bob = -int(round(2.5 * abs(math.sin(t * 2 * math.pi * 1.4))))
    elif pose == "idle":
        bob = -1 if math.sin(t * 2 * math.pi * 0.7) > 0.6 else 0
    oy = 1 + max(0, -bob) * 0 + (bob + 2)  # keep inside image; bob shifts body up

    def put(x, y, c):
        y += oy
        if 0 <= x < W and 0 <= y < H + 4:
            px[x, y] = c + (255,)

    # legs (drawn first, under the body)
    L = int(round(3 * legs))
    if L:
        phase = math.sin(t * 2 * math.pi * 2.2)
        for i, lx in enumerate((BX0 + 3, BX1 - 3)):
            off = 0
            lift = 0
            if pose == "walk":
                s = phase if i == 0 else -phase
                off = 1 if s > 0.3 else (-1 if s < -0.3 else 0)
                lift = 1 if s > 0.3 else 0
            for k in range(L - lift):
                put(lx + (off if k == L - lift - 1 else 0), BASE + k, BLUE_DK)
            put(lx + off + (1 if i else -1) * 0, BASE + L - lift - 1, BLUE_DK)
            if L >= 3:  # little feet
                put(lx + off + (1 if i else -1), BASE + L - lift - 1, BLUE_DK)

    # body
    for (x, y) in BODY:
        put(x, y, BLUE)
    # roof highlight (or, for the outline palette, the house's stroke all round)
    if "edge" in pal:
        for (x, y) in BODY:
            if any((x + ax, y + ay) not in BODY for ax, ay in ((1, 0), (-1, 0), (0, 1), (0, -1))):
                put(x, y, pal["edge"])
    else:
        for (x, y) in BODY:
            if (x, y - 1) not in BODY:
                put(x, y, BLUE_LT)
    # face: chevron eye (left) and block cursor eye (right), shifted by look
    fx = look
    if blink:
        for x in range(BX0 + 2, BX0 + 5):
            put(x + fx, 8, INK)
        for x in range(BX1 - 4, BX1 - 1):
            put(x + fx, 8, INK)
    else:
        for (dx, dy) in ((0, 0), (1, 1), (2, 2), (1, 3), (0, 4)):
            put(BX0 + 2 + dx + fx, 6 + dy, EYE)
        cur_on = pose != "type" or (int(t * 4) % 2 == 0)
        for x in range(BX1 - 4, BX1 - 1):
            for y in range(7, 10):
                if cur_on or y == 9:
                    put(x + fx, y, CUR)
    if pose == "cheer":  # little smile
        for x in range(BX0 + 5, BX1 - 4):
            put(x + fx, 11, INK)

    # arms
    A = int(round(4 * arms))
    if A:
        ay = 9
        for side, sx in ((-1, BX0 - 1), (1, BX1 + 1)):
            if pose == "wave" and side == 1:
                ang = math.sin(t * 2 * math.pi * 3) * 0.6
                for k in range(A):
                    put(sx + int(round(k * 0.4 * (1 + ang))), ay - 1 - k, BLUE_DK)
            elif pose == "cheer":
                for k in range(A):
                    put(sx + side * (k // 2), ay - 1 - k, BLUE_DK)
            elif pose == "type":
                tap = int(t * 8 + (0 if side < 0 else 1)) % 2
                for k in range(A):
                    put(sx + side * 0, ay + k - tap, BLUE_DK)
                put(sx - side, ay + A - 1 - tap, BLUE_DK)
            elif pose == "walk":
                sw = math.sin(t * 2 * math.pi * 2.2) * side
                for k in range(A):
                    put(sx + (1 if sw > 0.3 and k == A - 1 else 0) * side, ay + k, BLUE_DK)
            else:
                for k in range(A):
                    put(sx, ay + k, BLUE_DK)
    return img, bob


def draw(canvas: Image.Image, cx: float, ground: float, unit: float, t: float, *, flip=False,
         shadow=True, alpha=1.0, **kw):
    """Paste the mascot with its feet on `ground` (canvas px), centred at cx."""
    spr, bob = sprite(t, **kw)
    if flip:
        spr = spr.transpose(Image.FLIP_LEFT_RIGHT)
    w, h = spr.size
    big = spr.resize((int(w * unit), int(h * unit)), Image.NEAREST)
    if alpha < 1:
        a = big.getchannel("A").point(lambda v: int(v * alpha))
        big.putalpha(a)
    # feet sit at grid row BASE+3 (+ image offset 1+bob+2)
    feet_row = BASE + 3 + 3
    x = int(cx - w * unit / 2)
    y = int(ground - feet_row * unit)
    if shadow:
        ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        sw = unit * 9 * (1 - 0.1 * abs(bob))
        d.ellipse([cx - sw / 2, ground - unit * 0.6, cx + sw / 2, ground + unit * 0.6], fill=(0, 0, 0, int(110 * alpha)))
        if canvas.mode == "RGBA":
            canvas.alpha_composite(ov)
        else:
            canvas.paste(ov, (0, 0), ov)
    canvas.alpha_composite(big, (x, y)) if canvas.mode == "RGBA" else canvas.paste(big, (x, y), big)


def sparkle(canvas, x, y, unit, phase, color=(245, 247, 248)):
    """The wordmark's four-point sparkle, twinkling with phase 0..1."""
    d = ImageDraw.Draw(canvas, "RGBA")
    s = max(0.0, math.sin(phase * math.pi))
    r = unit * (1 + 2 * s)
    a = int(255 * s)
    d.polygon([(x, y - r), (x + r * 0.28, y - r * 0.28), (x + r, y), (x + r * 0.28, y + r * 0.28),
               (x, y + r), (x - r * 0.28, y + r * 0.28), (x - r, y), (x - r * 0.28, y - r * 0.28)],
              fill=color + (a,))


if __name__ == "__main__":
    # contact sheet of poses for review
    poses = [("idle", 0, 0), ("idle", 0.5, 0.5), ("idle", 1, 1), ("walk", 1, 1), ("walk", 1, 1),
             ("wave", 1, 1), ("type", 1, 1), ("hop", 1, 1), ("cheer", 1, 1)]
    sheet = Image.new("RGBA", (len(poses) * 200, 260), INK + (255,))
    for i, (p, l, a) in enumerate(poses):
        draw(sheet, 100 + i * 200, 220, 8, 0.13 * i, pose=p, legs=l, arms=a)
    sheet.save("mascot_sheet.png")
