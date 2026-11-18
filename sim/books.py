"""Two books, left where Adam often is. He's never made to pick them up.

This is a deliberate exception to "nothing hand-placed", asked for by Dennis
(like the canon event): two real, public-domain books by Michael Faraday,
written for young people, about how fire, matter and forces work.

- From day 3, each book is put on the spot Adam has walked on most lately.
- If he hasn't picked it up within 3 days, it moves to another spot he
  often visits. Once he has picked it up, it's an ordinary thing in the world:
  he can carry it, drop it, lose it, or burn it (books burn).
- Adam can't read yet. What he gets from a book now is its PICTURES: while he
  holds it, a page shows an experiment happening (made by this world's own rules,
  on the book's topics), and his brain learns from watching it. A surprising
  picture is interesting to him, so he might keep looking, or might not.
- The real text is kept with the book (books/*.txt) for when he can read.
"""
import os

from . import experiments as ex
from . import items as it
from .world import TICKS_PER_DAY, WATER

BOOK_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "books")
BOOKS = {
    "candle": {
        "title": "The Chemical History of a Candle", "author": "Michael Faraday", "year": 1861,
        "gutenberg": 14474, "hue": 0.05,
        "pages": ["spark_on_dry_grass", "spark_on_wet_grass", "stick_into_fire", "spark"],
    },
    "forces": {
        "title": "On the Various Forces of Nature", "author": "Michael Faraday", "year": 1860,
        "gutenberg": 14986, "hue": 0.9,
        "pages": ["spark", "plain_knock", "drink_fresh", "drink_sea",
                  "eat_safe_fruit", "eat_poison_fruit"],
    },
}
START_DAY = 3
MOVE_AFTER_DAYS = 3
TICKS_PER_PAGE = 4


def text_path(key):
    return os.path.join(BOOK_DIR, f"{key}.txt")


def _make(world, key):
    b = BOOKS[key]
    item = it.make_item(world, "book", hard=0.1, burn=0.9, dry=0.8,
                        length=0.3, weight=0.4, hue=b["hue"])
    item["book"] = key
    return item


def _find(world, key):
    """Where is the book? Returns ('tile', i, item) / ('hand', bot, item) / None."""
    def inside(item):
        if item.get("book") == key:
            return True
        return any(inside(p) for p in item.get("parts", []))
    for bot in world.bots:
        for h in bot.hands:
            if h is not None and inside(h):
                return ("hand", bot, h)
    for i, lst in world.items.items():
        for item in lst:
            if inside(item):
                return ("tile", i, item)
    return None


def _best_spot(world, avoid):
    best, best_n = None, -1
    for k, n in world.footsteps.items():
        i = int(k)
        if n > best_n and i not in avoid and world.walkable(i) and world.ground[i] not in WATER:
            best, best_n = i, n
    return best


def update(world):
    main = next((b for b in world.bots if b.is_main), None)
    if main is None:
        return
    # Where he spends his time (recent days count most).
    here = str(world.idx(main.x, main.y))
    world.footsteps[here] = world.footsteps.get(here, 0) + 1
    if world.tick % (10 * TICKS_PER_DAY) == 0:
        world.footsteps = {k: v // 2 for k, v in world.footsteps.items() if v > 1}

    # First time he picks one up.
    for h in main.hands:
        key = h.get("book") if h else None
        if key and not world.books.get(key, {}).get("found"):
            state = world.books.setdefault(key, {})
            state["found"] = True
            world.log(f"{main.name} picked up the book '{BOOKS[key]['title']}' for the first time. "
                      f"Nobody made him.", who=main.id, kind="book")

    if world.tick % 24 or world.tick < START_DAY * TICKS_PER_DAY:
        return
    for key, b in BOOKS.items():
        state = world.books.setdefault(key, {"found": False, "spots": [], "lost": False,
                                             "placed_tick": None, "pages_seen": 0})
        if state.get("lost"):
            continue
        where = _find(world, key)
        if state.get("placed_tick") is not None and where is None:
            state["lost"] = True
            world.log(f"The book '{b['title']}' is gone (burned or destroyed).", kind="book")
            continue
        if state.get("found"):
            continue
        waited = world.tick - (state["placed_tick"] or 0)
        if state["placed_tick"] is None or waited >= MOVE_AFTER_DAYS * TICKS_PER_DAY:
            spot = _best_spot(world, set(state["spots"]) | {s for o in world.books.values()
                                                          for s in o.get("spots", [])[-1:]})
            if spot is None:
                continue
            if where and where[0] == "tile":
                world.remove_item(where[1], where[2])
                item = where[2]
            else:
                item = _make(world, key)
            world.add_item(spot, item)
            state["spots"].append(spot)
            state["placed_tick"] = world.tick
            x, y = world.xy(spot)
            verb = "left at" if len(state["spots"]) == 1 else "moved to"
            world.log(f"The book '{b['title']}' was {verb} ({x},{y}), a spot Adam often visits.",
                      kind="book")


def read(world, bot):
    """While he holds a book, a page shows an experiment; his brain watches it."""
    if not bot.is_main or bot.brain is None or not hasattr(bot.brain, "see_page"):
        return
    for h in bot.hands:
        key = h.get("book") if h else None
        if not key or world.tick % TICKS_PER_PAGE:
            continue
        state = world.books[key]
        pages = BOOKS[key]["pages"]
        n = state.get("pages_seen", 0)
        before, action, y = ex.run(world, pages[n % len(pages)], world.seed * 31 + world.tick)
        bot.brain.see_page(before, action, y)
        state["pages_seen"] = n + 1
        if n == 0:
            world.log(f"{bot.name} looked at the pictures in '{BOOKS[key]['title']}' "
                      f"for the first time.", who=bot.id, kind="book")
        elif state["pages_seen"] in (50, 200, 1000, 5000):
            world.log(f"{bot.name} has looked at {state['pages_seen']} pictures in "
                      f"'{BOOKS[key]['title']}'.", who=bot.id, kind="book")
