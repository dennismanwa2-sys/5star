"""Things that can lie on the ground or be held.

The `kind` name is only for Dennis and the viewer. Bots never see it: they only
sense the numbers in `props` (minus the hidden ones, like poison).

Every thing is also made of hidden elements ("comp", see chemistry.py) and has a
temperature ("heat", in degrees). Its weight, how well it burns and how dry it is
come from what it's made of.
"""
from . import chemistry

PROP_KEYS = ("hard", "sharp", "sparks", "burn", "dry", "food", "poison",
             "length", "weight", "hue", "age", "lit", "heat")

# Props a bot cannot see by looking. It has to find these out by trying.
HIDDEN_PROPS = ("sparks", "food", "poison", "age")

VISIBLE_PROPS = tuple(k for k in PROP_KEYS if k not in HIDDEN_PROPS)

ROT_TICKS = 96 * 5  # fruit goes bad after about 5 days


AIR = 15.0   # starting temperature of new things


def make_item(world, kind, comp=None, fused=0, **props):
    item = {"id": world.new_id(), "kind": kind, "was": kind}
    for k in PROP_KEYS:
        item[k] = float(props.get(k, 0.0))
    item["heat"] = float(props.get("heat", AIR))
    if "parts" in props:
        item["parts"] = props["parts"]
    item["comp"] = dict(comp or {"grit": item["weight"] or 0.1})
    item["fused"] = fused
    item["bake"] = 0
    chemistry.derive(item)
    return item


def stone(world, flint, ore=False):
    r = world.rng
    comp = {"grit": 0.3, "rust": 0.2} if ore else {"grit": 0.49, "brine": 0.01}
    hue = 0.02 if ore else 0.15 if flint else 0.3 + 0.1 * r.random()
    return make_item(world, "stone", comp=comp, fused=1,
                     hard=0.6 + 0.4 * r.random(), sharp=0.15 * r.random(),
                     sparks=(0.5 + 0.5 * r.random()) if flint else 0.0,
                     length=0.15, hue=hue)


def stick(world, dry):
    return make_item(world, "stick", hard=0.3, length=1.0, hue=0.55,
                     comp={"flare": 0.08, "ember": 0.13, "grit": 0.02,
                           "mist": 0.01 + 0.07 * (1 - dry)})


def fruit(world, poison, hue):
    return make_item(world, "fruit", food=0.25, poison=1.0 if poison else 0.0,
                     length=0.1, hue=hue,
                     comp={"mist": 0.07, "ember": 0.02, "flare": 0.005, "grit": 0.005})


def grass_bundle(world, dry):
    return make_item(world, "grass", food=0.02, length=0.3, hue=0.7 - 0.3 * dry,
                     comp={"flare": 0.025, "ember": 0.01, "grit": 0.003,
                           "mist": 0.002 + 0.015 * (1 - dry)})


def lump(world, ground_name):
    """A handful of ground: clay, sand or soil."""
    comp, hue = {
        "clay": ({"grit": 0.26, "mist": 0.12, "brine": 0.02}, 0.05),
        "sand": ({"grit": 0.38, "mist": 0.01, "brine": 0.01}, 0.14),
        "soil": ({"grit": 0.25, "ember": 0.05, "mist": 0.08}, 0.1),
    }[ground_name]
    item = make_item(world, ground_name, comp=comp, fused=0, length=0.15, hue=hue)
    chemistry.derive(item, full=True)
    return item


def combined(world, a, b):
    """Two things held together. Generic physics only: no recipe is built in.
    What they're made of adds up, so a mix of two things can react as one."""
    comp = dict(a["comp"])
    for e, v in b["comp"].items():
        comp[e] = comp.get(e, 0.0) + v
    wa, wb = a["weight"] or 1e-9, b["weight"] or 1e-9
    item = make_item(world, "bundle", comp=comp, fused=min(a["fused"], b["fused"]),
                     hard=max(a["hard"], b["hard"]), sharp=max(a["sharp"], b["sharp"]),
                     sparks=max(a["sparks"], b["sparks"]),
                     length=a["length"] + b["length"], hue=(a["hue"] + b["hue"]) / 2,
                     food=a["food"] + b["food"], poison=max(a["poison"], b["poison"]),
                     heat=(a["heat"] * wa + b["heat"] * wb) / (wa + wb),
                     parts=[a, b])
    return item


def is_flammable(item):
    return item["burn"] > 0.5 and item["dry"] > 0.6


def book(world, hue):
    return make_item(world, "book", hard=0.1, length=0.3, hue=hue,
                     comp={"ember": 0.2, "flare": 0.12, "mist": 0.02, "grit": 0.06})


def visible(item):
    return [item[k] for k in VISIBLE_PROPS]


BROWN = 0.07


def ripen(item):
    """Fruit browns as it gets old: from half its fresh time on, its colour slides
    toward brown, fully brown a while after it has gone bad. (Age itself stays hidden;
    he can only see the colour.)"""
    if item.get("kind") != "fruit":
        return                      # cooked fruit etc. keep their own colour
    if "fresh_hue" not in item:
        item["fresh_hue"] = item["hue"]
    f = max(0.0, min(1.0, (item["age"] - 0.5 * ROT_TICKS) / ROT_TICKS))
    h0 = item["fresh_hue"]
    d = (BROWN - h0 + 0.5) % 1.0 - 0.5          # the short way round the colour wheel
    item["hue"] = (h0 + f * d) % 1.0
