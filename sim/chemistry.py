"""Chemistry: what things are made of, and how heat changes them.

This world has its own small periodic table (not Earth's). Every thing is a
mix of these hidden elements, by amount. Adam never sees the elements, only
what they make a thing look and feel like (hard, dark, light, hot, glowing...).

  flare  - burns fast with flames (in grass, wood, paper)
  ember  - burns slowly and very hot, glows without flames (wood, charcoal)
  mist   - water; dries off when warm, soaks in when it rains
  grit   - earthy stuff (stone, clay, sand); very hot clay fuses hard
  rust   - metal locked in rock (some stones)
  metal  - freed metal: hard, heavy, shiny
  brine  - salt; it's what's left in ash

General rules (no recipes; everything below follows from these):
  - Things warm up toward what's around them: a fire, the air, a hot hand.
  - Above ~100 degrees, mist dries off.
  - Above ~260 degrees, dry burnable stuff catches. Flare burns on its own
    with flames; ember only keeps burning while it's really hot (in a fire).
  - When everything burnable is gone, what's left is ash (grit + brine).
  - Clay held above ~650 degrees long enough fuses: it becomes hard and
    stays hard when wet.
  - Above ~950 degrees, rust and ember in the SAME thing swap: the ember
    takes the rust's partner away and metal is left.
  - Heat breaks down the poison in fruit.
  - A fire is as hot as what's burning in it: grass ~550, wood ~750,
    charcoal (ember with no flare left) ~1100.

What this makes possible (nothing tells him): a stick that burns out in his
hand leaves charcoal; wood left in a fire becomes ash; clay left in a wood
fire becomes pottery; ore mixed with charcoal in a charcoal fire gives metal;
cooked fruit loses its poison.
"""
import math

ELEMENTS = ("flare", "ember", "mist", "grit", "rust", "metal", "brine")
COLOUR = {"flare": 0.12, "ember": 0.78, "mist": 0.55, "grit": 0.08,
          "rust": 0.02, "metal": 0.6, "brine": 0.16}

IGNITE = 260.0
DRY_BOIL = 100.0
FUSE = 650.0
FUSE_TICKS = 40
SMELT = 950.0
FIRE_GRASS, FIRE_WOOD, FIRE_CHARCOAL = 550.0, 750.0, 1100.0


def clamp(v, lo=0.0, hi=1.0):
    return lo if v < lo else hi if v > hi else v


def amount(item, el):
    return item["comp"].get(el, 0.0)


def weight(item):
    return sum(item["comp"].values())


def derive(item, full=False):
    """Recompute what a thing looks/feels like from what it's made of."""
    c = item["comp"]
    w = sum(c.values()) or 1e-9
    item["weight"] = w
    item["burn"] = clamp(1.6 * (c.get("flare", 0) + c.get("ember", 0)) / w)
    item["dry"] = clamp(1 - 4 * c.get("mist", 0) / w)
    if not full:
        return
    earth = (c.get("grit", 0) + c.get("rust", 0) + c.get("brine", 0)) / w
    item["hard"] = clamp(0.95 * c.get("metal", 0) / w
                         + earth * (0.85 if item["fused"] else max(0.05, 0.45 - 3 * c.get("mist", 0) / w))
                         + 0.25 * c.get("ember", 0) / w + 0.02)
    sx = sum(v * math.sin(2 * math.pi * COLOUR[e]) for e, v in c.items())
    cx = sum(v * math.cos(2 * math.pi * COLOUR[e]) for e, v in c.items())
    item["hue"] = (math.atan2(sx, cx) / (2 * math.pi)) % 1.0
    item["kind"] = name_for(item, w)
    item.pop("parts", None)   # once changed by heat, a bundle is one material


def name_for(item, w):
    """A name for Dennis and the viewer only. Adam never sees it."""
    c = item["comp"]
    if c.get("metal", 0) / w > 0.1:
        return "metal" if c.get("metal", 0) / w > 0.5 else "metal-bearing lump"
    if item.get("was") in ("clay", "dried clay"):
        if item["fused"]:
            return "pottery"
        return "clay" if c.get("mist", 0) / w > 0.1 else "dried clay"
    burnable = (c.get("flare", 0) + c.get("ember", 0)) / w
    if item.get("was_burnable"):
        if c.get("flare", 0) / w < 0.02 and c.get("ember", 0) / w > 0.4:
            return "charcoal"
        if burnable < 0.05:
            return "ash"
        return "charred " + item.get("was", "thing")
    if item.get("food", 0) > 0:
        return "cooked " + item.get("was", "food")
    return item.get("was", item["kind"])


NOTABLE = ("charcoal", "ash", "dried clay", "pottery", "metal-bearing lump", "metal")


def materials_made(world, bot_id):
    """Actual held-item transformations, including legacy world-first evidence."""
    made = set()
    for event in world.history:
        if event.get('who') != bot_id:
            continue
        if event.get('kind') == 'chemistry_personal' and event.get('material'):
            made.add(event['material'])
        elif event.get('kind') == 'chemistry' and 'the first ' in event.get('text', ''):
            made.add(event['text'].split('the first ', 1)[1].split(' in this world', 1)[0])
    return sorted(made)


def _note_first(world, item, before):
    """The first time a material ever exists in this world goes in the history log."""
    kind = item["kind"]
    seen = getattr(world, "chem_firsts", None)
    if seen is None or kind == before:
        return
    if kind in NOTABLE or kind.startswith("cooked"):
        holder = next((b for b in world.bots for h in b.hands if h is item), None)
        if holder is not None and kind not in materials_made(world, holder.id):
            world.log(f"Chemistry: {holder.name} made {kind} in their own hands (from {item['was']}).",
                      who=holder.id, kind='chemistry_personal')
            world.history[-1]['material'] = kind
        if kind in seen:
            return
        seen.append(kind)
        how = f", in {holder.name}'s hand" if holder else ""
        world.log(f"Chemistry: the first {kind} in this world formed (from {item['was']}{how}).",
                  who=holder.id if holder else None, kind="chemistry")


def fire_temperature(world, i):
    """A fire is as hot as what's burning in it."""
    t = FIRE_GRASS
    for item in world.items.get(i, []):
        if item["lit"] > 0:
            c, w = item["comp"], weight(item) or 1e-9
            if c.get("flare", 0) / w < 0.02 and c.get("ember", 0) / w > 0.4:
                t = max(t, FIRE_CHARCOAL)
            else:
                t = max(t, FIRE_WOOD)
    return t


def heat_toward(item, target, rate):
    item["heat"] += (target - item["heat"]) * rate


def step(world, item, env, fire=None):
    """One tick of chemistry for one thing. `env` = air temperature around it,
    `fire` = the fire's temperature if it's in one. Returns False if it's gone."""
    if fire is None and item["lit"] <= 0 and abs(item["heat"] - env) < 0.5:
        return True   # nothing happening
    c = item["comp"]
    heat_toward(item, fire if fire is not None else env, 0.25 if fire is not None else 0.06)
    changed = False
    burning = False
    w = sum(c.values()) or 1e-9

    if item["heat"] > DRY_BOIL and c.get("mist", 0) > 0:
        c["mist"] = max(0.0, c["mist"] - 0.01)
        changed = True
    if item["heat"] > 120 and item.get("poison", 0) > 0:
        item["poison"] = max(0.0, item["poison"] - 0.05)      # heat breaks poison down

    if item["heat"] >= IGNITE and c.get("mist", 0) < 0.15 * w:
        if c.get("flare", 0) > 1e-4:
            c["flare"] = max(0.0, c["flare"] - 0.004)
            item["heat"] = max(item["heat"], 650.0)
            burning = changed = True
        if c.get("ember", 0) > 1e-4 and (fire is not None or item["heat"] > 500):
            c["ember"] = max(0.0, c["ember"] - (0.004 if fire is not None else 0.002))
            burning = changed = True
        if burning:
            item["was_burnable"] = True
            if item.get("food", 0) > 0:
                item["food"] = max(0.0, item["food"] - 0.01)  # charring ruins food

    if item["heat"] > SMELT and c.get("rust", 0) > 1e-4 and c.get("ember", 0) > 1e-4:
        swap = min(c["rust"], 0.01)
        c["rust"] -= swap
        c["metal"] = c.get("metal", 0.0) + 0.8 * swap
        c["ember"] = max(0.0, c["ember"] - 0.5 * swap)
        changed = True

    if (not item["fused"] and item["heat"] > FUSE and c.get("grit", 0) > 0.01
            and c.get("mist", 0) < 0.002 and item.get("was") in ("clay", "dried clay")):
        item["bake"] = item.get("bake", 0) + 1
        if item["bake"] >= FUSE_TICKS:
            item["fused"] = 1
            changed = True

    item["lit"] = 30.0 if burning else 0.0
    if changed:
        for e in [e for e, v in c.items() if v <= 1e-6]:
            del c[e]
        before = item["kind"]
        derive(item, full=True)
        _note_first(world, item, before)
        if weight(item) < 0.005:
            return False
    return True


def weather(item, wet):
    """Every 24 ticks: rain soaks porous things, dry air dries them."""
    c = item["comp"]
    porous = (c.get("flare", 0) + c.get("ember", 0) > 0) or (not item["fused"] and c.get("grit", 0) > 0)
    if not porous:
        return
    w = weight(item)
    if wet:
        c["mist"] = min(0.3 * w, c.get("mist", 0) + 0.02 * w)
    elif c.get("mist", 0) > 0:
        flat = 12 if item.get("flat") else 1          # thin flat things dry much faster
        c["mist"] = max(0.0, c["mist"] - 0.005 * w * flat)
    derive(item, full=item.get("was") in ("clay", "dried clay"))
