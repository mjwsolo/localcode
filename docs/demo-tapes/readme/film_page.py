"""Film a page headlessly, frame by frame (30 fps, 869x504 CSS at 1.75x = 1520x882, the terminal take size).
Each frame is a screenshot taken after stepping the script one 1/30 s tick, so scrolls and pointer
moves are perfectly smooth no matter how long a screenshot takes. Writes OUT/f-NNNNN.png + log.json.
Usage: viewer_rec.py URL OUT PLAN.json
PLAN: list of ["hold", s] | ["move", x, y, s] | ["click"] | ["clicksel", selector] | ["scroll", dy, s] | ["wheel_to", selector, s]"""
import json
import math
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL, OUT, PLAN = sys.argv[1], Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text())
OUT.mkdir(parents=True, exist_ok=True)
for f in OUT.glob("f-*.png"):
    f.unlink()
FPS = 30


def mj(u):
    u = max(0.0, min(1.0, u))
    return 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5


with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 869, "height": 504}, device_scale_factor=1.75)
    pg.goto(URL)
    pg.wait_for_load_state("networkidle")
    pg.wait_for_timeout(800)
    n = 0
    ptr = [None, None]
    log = []
    down = 0.0

    def shot():
        global n, down
        pg.evaluate("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
        pg.screenshot(path=str(OUT / f"f-{n:05d}.png"))
        log.append([ptr[0], ptr[1], down])
        down = max(0.0, down - 1 / (0.4 * FPS))
        n += 1

    for step in PLAN:
        kind = step[0]
        if kind == "hold":
            for _ in range(int(step[1] * FPS)):
                shot()
        elif kind == "move":
            x1, y1, s = step[1], step[2], step[3]
            x0, y0 = ptr if ptr[0] is not None else (x1 + 200, y1 + 120)
            k = int(s * FPS)
            for i in range(1, k + 1):
                u = mj(i / k)
                ptr[:] = [x0 + (x1 - x0) * u, y0 + (y1 - y0) * u - math.sin(math.pi * u) * 18]
                pg.mouse.move(*ptr)
                shot()
        elif kind == "movesel":
            bb = pg.locator(step[1]).first.bounding_box()
            x1, y1 = bb["x"] + min(bb["width"] / 2, 120), bb["y"] + bb["height"] / 2
            x0, y0 = ptr if ptr[0] is not None else (x1 + 200, y1 + 120)
            k = int(step[2] * FPS)
            for i in range(1, k + 1):
                u = mj(i / k)
                ptr[:] = [x0 + (x1 - x0) * u, y0 + (y1 - y0) * u - math.sin(math.pi * u) * 18]
                pg.mouse.move(*ptr)
                shot()
        elif kind == "clicksel":
            down = 1.0
            pg.locator(step[1]).first.click()
            pg.wait_for_timeout(120)
        elif kind == "click":
            down = 1.0
            pg.mouse.click(*ptr)
            pg.wait_for_timeout(120)
        elif kind == "scroll":
            dy, s = step[1], step[2]
            k = int(s * FPS)
            done = 0.0
            for i in range(1, k + 1):
                want = dy * mj(i / k)
                pg.evaluate(f"window.scrollBy(0, {want - done})")
                done = want
                shot()
    print("frames", n)
    json.dump({"frames": n, "pointer": log}, open(OUT / "log.json", "w"))
    b.close()
