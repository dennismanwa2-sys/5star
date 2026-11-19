"""Where rivers and lakes come from: rain running downhill.

Nobody places a river or a lake. When the world is made, it rains on the land
for a long time (in summary form) and the water does what water does:
  1. Rain falls everywhere, more on high ground (air cools as it rises).
     How wet each area is varies by place, so some worlds are wetter than others.
  2. Every drop runs downhill, tile by tile, until it reaches the sea.
  3. Where water gets stuck in a dip, it fills the dip up until it spills over
     the lowest edge. If enough water comes in, the dip becomes a lake.
  4. Where enough water has gathered on its way down, it carves a river.
     Streams join into bigger rivers. Wherever the land leads them to the
     sea is where the river mouth ends up.
  5. Rivers that run through rocky land wear the rock down and carry pebbles
     downstream (including spark stones, if the rock upstream has them).
"""
import heapq

from .noise import fbm

DIRS8 = ((0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1))
RIVER_TILES = 40      # a river forms where rain from about this many tiles has gathered
LAKE_TILES = 25       # a dip becomes a lake if rain from about this many tiles flows in
MIN_DEPTH = 0.002     # dips shallower than this just drain


def rainfall(world, seed):
    """How much rain each tile gets in an average year."""
    w, h = world.w, world.h
    wet = fbm(w, h, seed + 13, octaves=3, base_scale=w / 2)
    rain = [0.0] * (w * h)
    for i in range(w * h):
        if not world.is_sea(i):
            rain[i] = (0.3 + wet[i]) * (0.6 + 2.0 * max(0.0, world.height[i] - 0.3))
    return rain


def run_water(world, seed):
    """Let rain flow over the land and mark the rivers and lakes it makes."""
    w, h = world.w, world.h
    n = w * h
    height = world.height
    rain = rainfall(world, seed)
    r = world.rng

    # Water flows from every tile towards the sea. Start at the sea and work
    # inland, always from the lowest point reached so far ("priority flood").
    # A dip gets "filled" up to the level where it spills over.
    filled = list(height)
    downhill = [-1] * n
    done = [False] * n
    heap = []
    for i in range(n):
        x, y = i % w, i // w
        if world.is_sea(i) or x in (0, w - 1) or y in (0, h - 1):
            done[i] = True
            heapq.heappush(heap, (height[i], r.random(), i))
    while heap:
        level, _, i = heapq.heappop(heap)
        x, y = i % w, i // w
        for dx, dy in DIRS8:
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h:
                j = ny * w + nx
                if not done[j]:
                    done[j] = True
                    filled[j] = max(height[j], filled[i] + 1e-6)
                    downhill[j] = i
                    heapq.heappush(heap, (filled[j], r.random(), j))

    # Add up how much water passes through each tile on its way down.
    flow = list(rain)
    rocky = [1.0 if world.is_rock(i) else 0.0 for i in range(n)]      # rock upstream
    flinty = [1.0 if world.flint[i] else 0.0 for i in range(n)]       # spark rock upstream
    tiles = [0.0 if world.is_sea(i) else 1.0 for i in range(n)]       # land upstream
    for i in sorted(range(n), key=lambda k: -filled[k]):
        j = downhill[i]
        if j >= 0 and not world.is_sea(i):
            flow[j] += flow[i]
            rocky[j] += rocky[i]
            flinty[j] += flinty[i]
            tiles[j] += tiles[i]

    land = [i for i in range(n) if not world.is_sea(i)]
    avg_rain = sum(rain[i] for i in land) / max(1, len(land))

    # Lakes: dips that fill with enough water.
    is_dip = [filled[i] - height[i] > MIN_DEPTH and not world.is_sea(i) for i in range(n)]
    seen = [False] * n
    lakes = []
    for start in range(n):
        if not is_dip[start] or seen[start]:
            continue
        region, stack = [], [start]
        seen[start] = True
        while stack:
            i = stack.pop()
            region.append(i)
            x, y = i % w, i // w
            for dx, dy in DIRS8:
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h:
                    j = ny * w + nx
                    if is_dip[j] and not seen[j]:
                        seen[j] = True
                        stack.append(j)
        inflow = max(flow[i] for i in region)
        if inflow >= LAKE_TILES * avg_rain:
            lakes.append(region)

    lake_tiles = set(i for region in lakes for i in region)
    river_tiles = set(i for i in land
                      if i not in lake_tiles and flow[i] >= RIVER_TILES * avg_rain)
    # What each river carries: the share of rock (and spark rock) upstream of it.
    pebbles = {i: (rocky[i] / tiles[i], flinty[i] / max(1.0, rocky[i])) for i in river_tiles}
    return river_tiles, lake_tiles, pebbles
