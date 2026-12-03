"""Two books, left where Adam often is. He's never made to pick them up.

This is a deliberate exception to "nothing hand-placed", asked for by Dennis
(like the canon event): two real, public-domain books by Michael Faraday,
written for young people, about how fire, matter and forces work.

- From day 3, each book is put on the spot Adam has walked on most lately.
- If he hasn't picked it up within 3 days, it moves to another spot he
  often visits. Once he has picked it up, it's an ordinary thing in the world:
  he can carry it, drop it, lose it, or burn it (books burn).
- What a page shows depends on how well he reads (his own reading level):
    0: only a PICTURE: an experiment happening, by this world's own rules, on the
       book's topic. His brain learns from watching it.
    1-2: the picture + ONE written word under it, only for a word he already
       knows from his word memory. Seeing the same letter shapes with the same
       sounds is how he learns letters.
    3: the picture + a short simple sentence about it ("stone hit stone spark").
    4: the real words of the book (books/*.txt), as far as he can sound them out.
- If a picture shows something and he later does it himself and it works, it
  goes in his skill library ("copied from a book picture").
"""
import os
import re

from . import experiments as ex
from . import language
from . import worldmodel as wm
from . import items as it
from .world import TICKS_PER_DAY, WATER

BOOK_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "books")
BOOKS = {
    "candle": {
        "title": "The Chemical History of a Candle", "author": "Michael Faraday", "year": 1861,
        "gutenberg": 14474, "hue": 0.05,
        "pages": ["spark_on_dry_grass", "spark_on_wet_grass", "stick_into_fire", "spark",
                  "stick_burns_out", "clay_into_fire"],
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
BOOK_EXPERIMENTS = False    # when True at Level 4, untested readable book claims become curiosity hypotheses


def text_path(key):
    return os.path.join(BOOK_DIR, f"{key}.txt")


def _make(world, key):
    b = BOOKS[key]
    item = it.book(world, b["hue"])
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


def _held_book_key(item):
    if not item:
        return None
    if item.get("book"):
        return item["book"]
    for part in item.get("parts", ()):
        found = _held_book_key(part)
        if found:
            return found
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
        key = _held_book_key(h)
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


_TEXT = {}
_SENTS = {}


def _clean_body(key):
    path = text_path(key)
    if not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    start = text.find("*** START")
    end = text.find("*** END")
    if start >= 0:
        text = text[text.find("\n", start) + 1:end if end > start else None]
    return text


def book_words(key):
    """The real book's words (Project Gutenberg text), without the licence parts."""
    if key not in _TEXT:
        body = _clean_body(key)
        _TEXT[key] = re.findall(r"[a-z]+", body.lower()) if body else []
    return _TEXT[key]


def book_sentences_at(key, prev_pos, count=10):
    """Sentences from books/<key>.txt whose end word falls inside [prev_pos, prev_pos + count)."""
    if key not in _SENTS:
        body = _clean_body(key)
        spans = []
        idx = 0
        for raw in re.split(r"[.!?;\n]+", body):
            sent = raw.strip()
            n_words = len(re.findall(r"[a-z]+", sent.lower()))
            if n_words:
                spans.append((idx, idx + n_words, sent))
                idx += n_words
        _SENTS[key] = (idx, spans)
    total, spans = _SENTS[key]
    if not total or count <= 0:
        return []
    end_pos = prev_pos + count
    out = [sent for _, e, sent in spans if prev_pos < e <= end_pos]
    if end_pos > total:
        rem = end_pos - total
        out.extend(sent for _, e, sent in spans if 0 < e <= rem)
    return out


def ingest_source(world, text, source="source"):
    """Extract readable untested hypotheses from offline text for a Level 4+ Adam."""
    if not BOOK_EXPERIMENTS or not text:
        return []
    bot = next((b for b in world.bots if b.is_main), None)
    if bot is None:
        return []
    if bot.brain is None:
        from .brains import make_brain
        bot.brain = make_brain(bot)
    if getattr(world, "english", None) is not None and getattr(bot.brain, "english", None) is None:
        bot.brain.english = world.english
    if not hasattr(bot.brain, "add_hypothesis"):
        return []
    if getattr(bot.brain, "reading", {}).get("level", 0) < 4:
        return []
    from . import dialogue
    hyps = dialogue.extract_experiment_claims(world, text, source=source, require_known_words=True)
    added = []
    for h in hyps:
        if bot.brain.add_hypothesis(h):
            added.append(h)
            world.log(f"{bot.name} read an untested idea in {source}: '{h['claim']}'.",
                      who=bot.id, kind="book")
    return added


def sentence(page):
    """A short simple sentence about a picture, in the teacher's words."""
    v = language.vocab()
    action, y = page["action"], page["y"]
    event = None
    for name in ("flash", "fire", "sharper", "lit", "changed", "sick"):
        if y[wm.OUTCOMES.index(name)] > 0.5:
            event = v["events"].get(name)
            break
    if event is None:
        needs = y[wm.BINARY:]
        best = max(range(len(needs)), key=lambda k: needs[k])
        if needs[best] > 0.1:
            event = v["events"].get(wm.OUTCOMES[wm.BINARY + best])
    words = [page["names"].get("tool"), v["actions"].get(action[0]), page["names"].get("target"), event]
    return [w for w in words if w]


def make_page(world, key, bot, n):
    """One page, made for how well this reader reads."""
    pages = BOOKS[key]["pages"]
    page = ex.run_page(world, pages[n % len(pages)], world.seed * 31 + world.tick)
    level = bot.brain.reading["level"] if hasattr(bot.brain, "reading") else 0
    shown = {"main": page["main"]}
    main_word = page["names"].get(page["main"])
    if level >= 1 and main_word and bot.brain.words.knows(main_word):
        shown["caption"] = language.write(world, main_word)
    if level >= 3:
        shown["sentence"] = [language.write(world, w) for w in sentence(page)]
    if level >= 4:
        words = book_words(key)
        state = world.books[key]
        if words:
            pos = state.get("text_pos", 0)
            shown["text"] = [language.write(world, w) for w in words[pos:pos + 10]]
            state["text_pos"] = (pos + 10) % len(words)
            if pos == 0 and not state.get("text_started"):
                state["text_started"] = True
                world.log(f"{bot.name} started reading the actual words of '{BOOKS[key]['title']}'.",
                          who=bot.id, kind="book")
        elif not state.get("text_missing_logged"):
            state["text_missing_logged"] = True
            world.log(f"{bot.name} is ready to read '{BOOKS[key]['title']}', but its text isn't "
                      f"downloaded yet (python -m sim fetch-books).", who=bot.id, kind="book")
    return page, shown


def read(world, bot):
    """While he holds a book, a page shows an experiment; his brain watches it."""
    if not bot.is_main or bot.brain is None or not hasattr(bot.brain, "see_page"):
        return
    for h in bot.hands:
        key = _held_book_key(h)
        if not key or world.tick % TICKS_PER_PAGE:
            continue
        state = world.books[key]
        pages = BOOKS[key]["pages"]
        n = state.get("pages_seen", 0)
        prev_pos = state.get("text_pos", 0)
        page, shown = make_page(world, key, bot, n)
        bot.brain.see_page(page["before"], page["action"], page["y"], shown)
        state["pages_seen"] = n + 1
        if BOOK_EXPERIMENTS and getattr(bot.brain, "reading", {}).get("level", 0) >= 4:
            for sent in book_sentences_at(key, prev_pos, 10):
                ingest_source(world, sent, source=key)
            page_sent = " ".join(sentence(page))
            if page_sent:
                ingest_source(world, page_sent, source=key)
        if n == 0:
            world.log(f"{bot.name} looked at the pictures in '{BOOKS[key]['title']}' "
                      f"for the first time.", who=bot.id, kind="book")
        elif state["pages_seen"] in (50, 200, 1000, 5000):
            world.log(f"{bot.name} has looked at {state['pages_seen']} pictures in "
                      f"'{BOOKS[key]['title']}'.", who=bot.id, kind="book")
