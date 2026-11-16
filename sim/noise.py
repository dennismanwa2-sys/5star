"""Smooth random noise, used to generate terrain layouts."""
import random


def value_noise(w, h, scale, seed):
    rng = random.Random(seed)
    gw, gh = int(w / scale) + 2, int(h / scale) + 2
    grid = [[rng.random() for _ in range(gw)] for _ in range(gh)]
    out = [0.0] * (w * h)
    for y in range(h):
        fy = y / scale
        y0 = int(fy)
        ty = fy - y0
        ty = ty * ty * (3 - 2 * ty)
        for x in range(w):
            fx = x / scale
            x0 = int(fx)
            tx = fx - x0
            tx = tx * tx * (3 - 2 * tx)
            a, b = grid[y0][x0], grid[y0][x0 + 1]
            c, d = grid[y0 + 1][x0], grid[y0 + 1][x0 + 1]
            out[y * w + x] = (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty
    return out


def fbm(w, h, seed, octaves=4, base_scale=24.0):
    """Layered noise: big shapes plus smaller detail. Values roughly 0..1."""
    total = [0.0] * (w * h)
    amp, norm, scale = 1.0, 0.0, base_scale
    for o in range(octaves):
        layer = value_noise(w, h, max(scale, 2.0), seed * 31 + o)
        for i in range(w * h):
            total[i] += layer[i] * amp
        norm += amp
        amp *= 0.5
        scale /= 2
    return [v / norm for v in total]
