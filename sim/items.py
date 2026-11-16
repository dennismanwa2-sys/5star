"""Things that can lie on the ground or be held.

The `kind` name is only for Dennis and the viewer. Bots never see it: they only
sense the numbers in `props` (minus the hidden ones, like poison).
"""

PROP_KEYS = ("hard", "sharp", "sparks", "burn", "dry", "food", "poison",
             "length", "weight", "hue", "age", "lit")

# Props a bot cannot see by looking. It has to find these out by trying.
HIDDEN_PROPS = ("sparks", "food", "poison", "age")

VISIBLE_PROPS = tuple(k for k in PROP_KEYS if k not in HIDDEN_PROPS)

ROT_TICKS = 96 * 5  # fruit goes bad after about 5 days


def make_item(world, kind, **props):
    item = {"id": world.new_id(), "kind": kind}
    for k in PROP_KEYS:
        item[k] = float(props.get(k, 0.0))
    if "parts" in props:
        item["parts"] = props["parts"]
    return item


def stone(world, flint):
    r = world.rng
    return make_item(world, "stone",
                     hard=0.6 + 0.4 * r.random(), sharp=0.15 * r.random(),
                     sparks=(0.5 + 0.5 * r.random()) if flint else 0.0,
                     length=0.15, weight=0.5,
                     hue=0.15 if flint else 0.3 + 0.1 * r.random())


def stick(world, dry):
    return make_item(world, "stick", hard=0.3, burn=0.8, dry=dry,
                     length=1.0, weight=0.3, hue=0.55)


def fruit(world, poison, hue):
    return make_item(world, "fruit", food=0.25, burn=0.1, poison=1.0 if poison else 0.0,
                     length=0.1, weight=0.1, hue=hue)


def grass_bundle(world, dry):
    return make_item(world, "grass", burn=1.0, dry=dry, food=0.02,
                     length=0.3, weight=0.05, hue=0.7 - 0.3 * dry)


def combined(world, a, b):
    """Two things held together. Generic physics only: no recipe is built in."""
    return make_item(world, "bundle",
                     hard=max(a["hard"], b["hard"]), sharp=max(a["sharp"], b["sharp"]),
                     sparks=max(a["sparks"], b["sparks"]), burn=max(a["burn"], b["burn"]),
                     dry=(a["dry"] + b["dry"]) / 2, length=a["length"] + b["length"],
                     weight=a["weight"] + b["weight"], hue=(a["hue"] + b["hue"]) / 2,
                     parts=[a, b])


def is_flammable(item):
    return item["burn"] > 0.5 and item["dry"] > 0.6


def visible(item):
    return [item[k] for k in VISIBLE_PROPS]
