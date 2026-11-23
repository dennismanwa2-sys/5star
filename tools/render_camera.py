"""Turn camera frames into an animated GIF you can watch on any device.

  python tools/render_camera.py saves/camera.json.gz adam.gif [frames per second]

Needs Pillow:  pip install pillow
Map: blue water (dark = sea), sand, brown soil, red-brown clay, grey rock; green dots =
grass, bushes (red dot = fruit), trees; orange = fire; small brown lines = sticks;
dark ring = a hollow. Adam is the white square in the middle (blue rim = wearing
something). Bars at the bottom: hunger, thirst, warmth, energy, health.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image, ImageDraw   # noqa: E402

from sim import camera             # noqa: E402

CELL = 14
GROUND = [(20, 50, 120), (60, 110, 190), (80, 140, 210), (220, 200, 140),
          (110, 85, 50), (150, 85, 60), (128, 128, 128)]
PLANT = [None, (120, 190, 80), (60, 150, 60), (30, 100, 40), (165, 180, 80)]
NEEDS = ("hunger", "thirst", "warmth", "energy", "health")
BAR = [(200, 160, 60), (80, 150, 230), (230, 90, 60), (160, 160, 230), (90, 200, 120)]


def draw(fr):
    n = len(fr["tiles"])
    w, h = n * CELL, n * CELL + 70
    img = Image.new("RGB", (w, h), (15, 15, 20))
    d = ImageDraw.Draw(img)
    night = fr["hour"] < 6 or fr["hour"] >= 19
    tiles = fr["tiles"]

    def height(r, c):
        r, c = min(n - 1, max(0, r)), min(n - 1, max(0, c))
        t = tiles[r][c]
        return t[7] if t is not None and len(t) > 7 else 0.5

    air = fr.get("air", 15)
    for r, row in enumerate(tiles):
        for c, t in enumerate(row):
            x0, y0 = c * CELL, r * CELL
            if t is None:
                continue
            ground, plant, fire, items, sticks, dug, fruit = t[:7]
            col = GROUND[ground]
            if ground > 2:                                     # light and shade from heights
                k = 1 + 9 * ((height(r, c + 1) - height(r, c - 1)) + (height(r + 1, c) - height(r - 1, c)))
                k = max(0.45, min(1.5, k))
                col = tuple(min(255, int(v * k)) for v in col)
                tt = air - 20 * max(0, height(r, c) - 0.4)
                snow = max(0.0, min(1.0, -tt / 6 + 0.15)) if air < 4 else 0
                col = tuple(int(v + (240 - v) * snow) for v in col)
            if night:
                col = (col[0] // 3, col[1] // 3, int(col[2] // 2.2))
            d.rectangle([x0, y0, x0 + CELL - 1, y0 + CELL - 1], fill=col)
            if dug >= 5:
                d.ellipse([x0 + 2, y0 + 2, x0 + CELL - 3, y0 + CELL - 3], outline=(40, 25, 10), width=2)
            if plant and PLANT[plant]:
                s = 2 + min(plant, 3) * 2 if plant != 4 else 5
                cx, cy = x0 + CELL // 2, y0 + CELL // 2
                d.ellipse([cx - s, cy - s, cx + s, cy + s], fill=PLANT[plant])
                if fruit:
                    d.ellipse([cx + 1, cy - 4, cx + 4, cy - 1], fill=(220, 40, 40))
            for k in range(min(sticks, 3)):
                d.line([x0 + 2, y0 + 3 + 3 * k, x0 + CELL - 3, y0 + 5 + 3 * k], fill=(120, 80, 30), width=2)
            if fire:
                d.polygon([(x0 + CELL // 2, y0 + 1), (x0 + 2, y0 + CELL - 2), (x0 + CELL - 2, y0 + CELL - 2)],
                          fill=(255, 140, 20))
    m = (n // 2) * CELL
    d.rectangle([m + 3, m + 3, m + CELL - 4, m + CELL - 4], fill=(250, 250, 250),
                outline=(60, 120, 255) if fr.get("worn") else (0, 0, 0), width=2)
    y = n * CELL + 4
    act = " ".join(str(a) for a in fr["action"]) if fr.get("action") else "-"
    d.text((4, y), f"day {fr['day']} {fr['season']} {fr['hour']:02d}:00  {fr['weather']}  "
                   f"lvl {fr.get('level')}  life {fr['life']}", fill=(230, 230, 230))
    d.text((4, y + 14), f"feels {fr['felt']}C   doing: {act}", fill=(230, 230, 230))
    for k, v in enumerate(fr["needs"]):
        bx = 4 + k * (w - 8) // 5
        bw = (w - 8) // 5 - 6
        d.rectangle([bx, y + 32, bx + bw, y + 40], outline=(90, 90, 90))
        d.rectangle([bx, y + 32, bx + int(bw * max(0, min(1, v))), y + 40], fill=BAR[k])
        d.text((bx, y + 44), NEEDS[k], fill=(170, 170, 170))
    if not fr["alive"]:
        d.text((w // 2 - 40, n * CELL // 2 - 20), "BAD DREAM", fill=(255, 60, 60))
    return img


def render(frames, out, fps=10):
    imgs = [draw(f) for f in frames]
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0,
                 optimize=True)
    return out


if __name__ == "__main__":
    fps = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    print(render(camera.load(sys.argv[1]), sys.argv[2], fps))
