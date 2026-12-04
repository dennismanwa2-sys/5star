"""Command line.

  python -m sim new [--seed N] [--size 96]     start a new world (overwrites the save)
  python -m sim run [--ticks N] [--until 07:00] [--view] [--speed TPS]
  python -m sim story                         print the history log
  python -m sim book                          print Adam's knowledge book
  python -m sim exams                         physics exam results
  python -m sim fetch-books                   download the two books' text (Project Gutenberg)
  python -m sim words                         Adam's word memory, reading level, skill library
  python -m sim dictionary                    Adam's world dictionary (names + his own notes)
  python -m sim english                       Adam's English (trained from stories on the laptop)
  python -m sim grounding --action eat --target water   text-to-outcome guesses (read only)
  python -m sim add-ai / add-listener         add an AI-powered bot / a rule-based listener
  python -m sim ready [save ...]              is Adam ready for a partner? (Dennis's checklist)
  python -m sim new --training --save X       a training island (winters grow with him)
  python -m sim move-brain --from X --into Y  move Adam's brain (and words) from X into Y
  python -m sim grow-brain                    grow his brain into the bigger neural one
"""
import argparse
import datetime
import json
import os
import random
import sys
import time

from . import engine
from .world import SEASONS, TICKS_PER_DAY

SAVE = os.path.join("saves", "world.json.gz")
AUTOSAVE_EVERY = 1000


def _clock_line(world):
    alive = [f"{b.name} (life {b.life})" if b.is_main else b.name
             for b in world.bots if b.alive]
    return (f"tick {world.tick} | year {world.year} {SEASONS[world.season]} day "
            f"{world.day % 30 + 1} {int(world.hour):02d}:00 | {world.weather} | "
            f"fires {len(world.fires)} | alive: {', '.join(alive) or 'nobody'}")


def _deadline(until):
    if not until:
        return None
    hh, mm = (int(v) for v in until.split(":"))
    now = datetime.datetime.now()
    end = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if end <= now:
        end += datetime.timedelta(days=1)
    return end


def cmd_new(args):
    if os.path.exists(args.save) and not args.force:
        print(f"A save already exists at {args.save}. Use --force to replace it.")
        return 1
    seed = args.seed if args.seed is not None else random.randrange(1_000_000)
    world = engine.new_world(seed, args.size, args.brain)
    if args.training:
        from . import training
        training.start(world)
    engine.save(world, args.save)
    print(f"New world, seed {seed}. Saved to {args.save}.")
    for e in world.history:
        print(" ", e["text"])
    return 0


def cmd_run(args):
    if not os.path.exists(args.save):
        print("No save yet. Run:  python -m sim new")
        return 1
    world = engine.load(args.save)
    print("Loaded.", _clock_line(world))
    viewer = None
    if args.view:
        from .viewer import Viewer
        viewer = Viewer(world, port=args.port)
        viewer.start()
        print(f"Viewer: open http://localhost:{args.port} in Chrome")
    from . import aibot
    aibot.set_budget(args.ai_calls)
    if any(b.brain_kind == "ai" and b.alive for b in world.bots):
        print(f"AI bot present: model {aibot.MODEL}, at most {args.ai_calls} AI calls this run.")
    deadline = _deadline(args.until)
    start_tick = world.tick
    seen = len(world.history)
    delay = 1.0 / args.speed if args.speed else 0.0
    try:
        while True:
            if args.ticks and world.tick - start_tick >= args.ticks:
                break
            if deadline and datetime.datetime.now() >= deadline:
                print("Bedtime.")
                break
            if not engine.anyone_alive(world) and not args.view:
                print("Nobody is alive. The world stops here.")
                break
            if viewer:
                with viewer.lock:
                    engine.step(world)
            else:
                engine.step(world)
            for e in world.history[seen:]:
                print(f"  [{e['tick']}] {e['text']}")
            seen = len(world.history)
            if world.tick % AUTOSAVE_EVERY == 0:
                engine.save(world, args.save)
            if world.tick % TICKS_PER_DAY == 0:
                print(_clock_line(world))
            if delay:
                time.sleep(delay)
            elif viewer and not engine.anyone_alive(world):
                time.sleep(0.2)
    except KeyboardInterrupt:
        print("\nStopped.")
    engine.save(world, args.save)
    print("Saved.", _clock_line(world))
    from . import aibot as _ai
    if _ai.calls_used():
        print(f"AI calls used this run: {_ai.calls_used()}")
    return 0


def cmd_story(args):
    world = engine.load(args.save)
    for e in world.history:
        d = e["tick"] // TICKS_PER_DAY
        print(f"day {d:>5}  {e['text']}")
    return 0


def cmd_book(args):
    """Print the main bot's knowledge book: what it has figured out by itself."""
    from .brains import make_brain
    world = engine.load(args.save)
    bot = next((b for b in world.bots if b.is_main), None)
    if bot is None or bot.brain_kind not in ("learning", "neural"):
        print("No learning brain in this world.")
        return 1
    model = make_brain(bot).model
    print(f"{bot.name}'s knowledge book (his own experiments, in words for you):")
    print("  ", model.skill_report())
    for b in model.beliefs(args.limit):
        print(f"  {b['what']}  ->  {'; '.join(b['then'])}   [tried {b['tries']}x]")
    return 0


def cmd_exams(args):
    world = engine.load(args.save)
    if not world.exams:
        print("No exams yet (the first one is on day 30).")
        return 0
    for e in world.exams:
        print(f"day {e['day']:>5}  score {e['score']:>3}  (newborn {e['newborn']})")
    print("Latest exam, question by question:")
    for r in world.exams[-1]["rows"]:
        print(f"  {r['words']:60} expected {r['expected']:.0%}  real {r['real']:.0%}")
    bio = getattr(world, "bio_exams", [])
    if bio:
        print("\nBiology exams (how living things change over days):")
        for e in bio:
            print(f"day {e['day']:>5}  score {e['score']:>3}  (newborn {e['newborn']})  "
                  f"places compared: {e['returns']}")
        print("Latest biology exam, question by question:")
        for r in bio[-1]["rows"]:
            print(f"  {r['words']:66} expected {r['expected']:.0%}  real {r['real']:.0%}")
    return 0


def cmd_fetch_books(args):
    """Download the two books' text from Project Gutenberg (public domain)."""
    import urllib.request
    from . import books
    os.makedirs(books.BOOK_DIR, exist_ok=True)
    for key, b in books.BOOKS.items():
        url = f"https://www.gutenberg.org/cache/epub/{b['gutenberg']}/pg{b['gutenberg']}.txt"
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                text = r.read().decode("utf-8", "replace")
        except OSError as e:
            print(f"Couldn't download '{b['title']}': {e}")
            continue
        if b["title"].split()[-1].lower() not in text[:3000].lower():
            print(f"Downloaded {url}, but it doesn't look like '{b['title']}'. Not saved.")
            continue
        with open(books.text_path(key), "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Saved '{b['title']}' ({len(text)//1000} KB) to {books.text_path(key)}")
    return 0


def cmd_add_ai(args):
    world = engine.load(args.save)
    bot = engine.add_ai_bot(world, args.name)
    engine.save(world, args.save)
    print(f"Added {bot.name} (AI-powered) at ({bot.x},{bot.y}). It thinks with Claude when an "
          f"API key is set (ANTHROPIC_API_KEY); otherwise it lives on habits.")
    return 0


def cmd_dictionary(args):
    """Adam's world dictionary: names that came to him, and what he wrote under them."""
    from .brains import make_brain
    from . import dictionary
    world = engine.load(args.save)
    adam = next((b for b in world.bots if b.is_main), None)
    if adam is None:
        print("No Adam in this world.")
        return 0
    if adam.brain is None:
        adam.brain = make_brain(adam)
    entries = getattr(adam.brain, "dictionary", None)
    if entries is None or not entries.entries:
        print("His dictionary is empty so far.")
        return 0
    print(f"{adam.name}'s dictionary ({len(entries.entries)} names). Everything under a name "
          "is from his own experience:")
    for line in dictionary.describe(entries.entries, adam.brain.words):
        print("  " + line)
    return 0


def cmd_english(args):
    """How far Adam's English has come (trained on the laptop: tools/train_english.py)."""
    from . import english
    m = english.load_for(args.save)
    if m is None:
        print("No English yet. On the laptop: python tools/get_english.py, then "
              "python tools/train_english.py --hours 8")
        return 0
    known = int((m.seen[2:] >= 50).sum())
    print(f"Adam's English: {m.tokens:,} words read in stories; {known} of {len(m.words) - 2} words "
          f"read often enough to count as understood; surprise {m.loss:.2f} (lower is better).")
    for start in ("once upon a time there was a", "the fire was", "he drank the", "the stone was"):
        print(f"  {start} ... {', '.join(w for w, _ in m.next_words(start, 5))}")
    import os, re
    for name in ("candle", "forces"):
        p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "books", f"{name}.txt")
        if os.path.exists(p):
            words = re.findall(r"[a-z]+", open(p, encoding="utf-8", errors="ignore").read().lower())
            share = sum(1 for w in words if m.knows(w)) / max(1, len(words))
            print(f"  Faraday's '{name}' book: he'd understand {share:.0%} of its words.")
    # Grounding: which story words sit closest to words from his own world?
    import numpy as np
    E = m.E / (np.linalg.norm(m.E, axis=1, keepdims=True) + 1e-9)
    for w in ("fire", "water", "stone", "tree", "fruit"):
        i = m.index.get(w)
        if i is not None:
            near = np.argsort(-(E @ E[i]))[1:6]
            print(f"  '{w}' (from his world) is closest to: {', '.join(m.words[j] for j in near)}")
    return 0


def cmd_grounding(args):
    from .brains import make_brain
    from . import worldmodel as wm
    world = engine.load(args.save)
    bot = next((b for b in world.bots if b.is_main), None)
    if bot is None:
        print('No main bot in this save.')
        return 1
    brain = bot.brain or make_brain(bot)
    if not hasattr(brain, 'grounding'):
        print('This brain has no text-to-outcome learner.')
        return 0
    g = brain.grounding
    print(f'Grounding: {g.examples} observed captions; {len(g.vectors)} word vectors linked.')
    print('Condition labels paired with sensed moisture:', brain.properties.counts)
    roles = [args.tool, args.action, args.target]
    guess = g.predict(roles, getattr(world, 'english', None), args.condition)
    if guess is None:
        print('No prediction: no paired experience yet, missing English, or an unavailable word.')
        return 0
    print('Caption roles: tool / action / target:', ' / '.join(w or '(none)' for w in roles))
    print('These are learned guesses, not verified facts or a conversation response.')
    if args.condition:
        print('Condition of nearby vegetation:', args.condition)
    for name, value in zip(wm.OUTCOMES, guess):
        print(f'  {name}: {value:.3f}')
    return 0


def cmd_words(args):
    """Adam's word memory, the teacher's record, his reading level and skills."""
    from .brains import make_brain
    from . import language
    world = engine.load(args.save)
    bot = next((b for b in world.bots if b.is_main), None)
    brain = make_brain(bot)
    if not hasattr(brain, "words"):
        print("No learning brain in this world.")
        return 1
    print(f"{bot.name}'s word memory:")
    for r in brain.words.summary(brain.steps):
        rec = world.teacher.get(str(bot.id), {}).get(r["word"], {})
        state = "learned" if rec.get("learned") else f"{rec.get('correct', 0)} correct uses"
        print(f"  {r['word']:10} means: {', '.join(r['means']):24} heard {r['heard']:>3}x  "
              f"said {r['used']:>3}x  strength {r['strength']:.2f}  ({state})")
    print("Reading:", brain.reading_summary())
    print("Skill library:")
    for k, v in brain.skills.items():
        print(f"  {k}  [{v['from']}, worked {v['times']}x]")
    print(f"(The teacher's words are in {language.VOCAB_FILE})")
    return 0


def cmd_add_listener(args):
    world = engine.load(args.save)
    bot = engine.add_listener(world, args.name)
    engine.save(world, args.save)
    print(f"Added {bot.name} (rule-based listener) at ({bot.x},{bot.y}).")
    return 0


def cmd_move_brain(args):
    """Move the main bot's brain (everything he learned, his words) from one world into
    another. His body there stays where it is; the old world keeps a copy of nothing:
    one brain, one place."""
    src_w, dst_w = engine.load(args.src), engine.load(args.into)
    src = next(b for b in src_w.bots if b.is_main)
    dst = next(b for b in dst_w.bots if b.is_main)
    if src.brain_kind != dst.brain_kind:
        print(f"Different kinds of brain ({src.brain_kind} vs {dst.brain_kind}). Nothing moved.")
        return 1
    dst.brain_state = src.brain_state
    dst.brain = None
    dst_w.teacher[str(dst.id)] = src_w.teacher.get(str(src.id), {})
    dst_w.log(f"{dst.name}'s brain arrived from {os.path.basename(args.src)} "
              f"(trained there for {src_w.tick // TICKS_PER_DAY} days).", who=dst.id, kind="brain")
    engine.save(dst_w, args.into)
    src.brain_state = {}
    src.alive = False
    src_w.log(f"{src.name}'s brain moved to {os.path.basename(args.into)}.", kind="brain")
    engine.save(src_w, args.src)
    print(f"Moved {src.name}'s brain from {args.src} into {args.into}.")
    return 0


def cmd_grow_brain(args):
    """Grow the main bot's learning brain into the bigger neural one (keeps everything)."""
    from . import neural
    world = engine.load(args.save)
    bot = next(b for b in world.bots if b.is_main)
    if not neural.grow(bot):
        print(f"{bot.name}'s brain is '{bot.brain_kind}', not 'learning'. Nothing changed.")
        return 1
    world.log(f"{bot.name}'s brain grew: a neural network now sits next to his simple one.",
              who=bot.id, kind="brain")
    engine.save(world, args.save)
    print(f"Grew {bot.name}'s brain. Same Adam today; the new part learns from here on.")
    return 0


def cmd_ready(args):
    from . import ready
    paths = args.saves or [args.save]
    worlds = [engine.load(p) for p in paths]
    print(ready.report(worlds, [os.path.basename(p) for p in paths]))
    return 0


def cmd_ask(args):
    from . import dialogue
    world = engine.load(args.save)
    res = dialogue.reply(world, " ".join(args.text), require_known_words=args.strict)
    print(res["reply"])
    return 0


def cmd_verify_claim(args):
    from . import dialogue
    world = engine.load(args.save)
    res = dialogue.verify_claim(world, " ".join(args.text), source=args.source,
                                require_known_words=args.strict)
    print(f"[{res['verdict']}] {res['reply']}")
    return 0


def cmd_check_source(args):
    from . import dialogue
    world = engine.load(args.save)
    if args.file:
        with open(args.file, encoding="utf-8", errors="ignore") as f:
            text = f.read()
        source = args.source or os.path.basename(args.file)
    else:
        text = " ".join(args.text)
        source = args.source
    rep = dialogue.check_source_text(world, text, source=source, require_known_words=args.strict)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(rep["summary"])
        for r in rep["results"]:
            print(f"  [{r['verdict']}] {r['claim']} -> {r['reply']}")
    return 0


def cmd_meaning(args):
    from . import dialogue
    world = engine.load(args.save)
    p = dialogue.meaning_profile(world, args.word)
    print(f"Word: '{p['word']}'  learned={p['teacher_learned']} ({p['correct_uses']}/{p['learn_after']} uses, "
          f"heard {p['heard']}x, said {p['said']}x, strength {p['strength']:.2f})")
    print(f"  world senses: {', '.join(p['world_senses']) or 'none yet'}")
    if p["dictionary_effects"]:
        for act, d in p["dictionary_effects"].items():
            eff = ", ".join(f"{k} {v}x" for k, v in d["effects"].items()) or "nothing noticeable"
            print(f"  world dictionary ({act} {d['times']}x): {eff}")
    else:
        print("  world dictionary: no recorded hands-on trials yet")
    print(f"  SimpleWiki definition: {p['definition'] or 'none matched yet'}")
    if p["story_neighbors"]:
        print(f"  story context neighbors (not synonyms): {', '.join(p['story_neighbors'])}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m sim")
    p.add_argument("--save", default=SAVE)
    sub = p.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new")
    n.add_argument("--seed", type=int)
    n.add_argument("--size", type=int, default=96)
    n.add_argument("--force", action="store_true")
    n.add_argument("--training", action="store_true",
                   help="a training island: winters start mild and grow with Adam")
    n.add_argument("--brain", default="neural", choices=["learning", "neural", "random"],
                   help="Adam's brain (random = the old button-presser, for comparison)")
    r = sub.add_parser("run")
    r.add_argument("--ticks", type=int, default=0, help="stop after this many ticks")
    r.add_argument("--until", help="stop at this clock time, e.g. 07:00 (bedtime)")
    r.add_argument("--view", action="store_true", help="open the map viewer")
    r.add_argument("--port", type=int, default=8765)
    r.add_argument("--speed", type=float, default=0, help="ticks per second (0 = as fast as possible)")
    r.add_argument("--ai-calls", type=int, default=50,
                   help="most Claude API calls the AI bot may make this run (default 50)")
    sub.add_parser("story")
    bk = sub.add_parser("book")
    bk.add_argument("--limit", type=int, default=40)
    sub.add_parser("exams")
    sub.add_parser("fetch-books")
    sub.add_parser("words")
    sub.add_parser("dictionary")
    sub.add_parser("english")
    gr = sub.add_parser("grounding")
    gr.add_argument('--tool', default=None)
    gr.add_argument('--action', required=True)
    gr.add_argument('--target', required=True)
    gr.add_argument('--condition', default=None, help='word for nearby vegetation, e.g. wet/dry')
    mb = sub.add_parser("move-brain")
    mb.add_argument("--from", dest="src", required=True)
    mb.add_argument("--into", required=True)
    sub.add_parser("grow-brain")
    rd = sub.add_parser("ready")
    rd.add_argument("saves", nargs="*", help="several saves = several islands")
    li = sub.add_parser("add-listener")
    li.add_argument("--name", default="Eve")
    ai = sub.add_parser("add-ai")
    ai.add_argument("--name", default="Nova")
    ask = sub.add_parser("ask")
    ask.add_argument("--strict", action="store_true", help="require learned words in Adam's vocabulary")
    ask.add_argument("text", nargs="+")
    vc = sub.add_parser("verify-claim")
    vc.add_argument("--source", default=None)
    vc.add_argument("--strict", action="store_true")
    vc.add_argument("text", nargs="+")
    cs = sub.add_parser("check-source")
    cs.add_argument("--source", default=None)
    cs.add_argument("--file", default=None, help="offline text file of source claims")
    cs.add_argument("--strict", action="store_true")
    cs.add_argument("--json", action="store_true")
    cs.add_argument("text", nargs="*")
    mn = sub.add_parser("meaning")
    mn.add_argument("word")
    args = p.parse_args(argv)
    return {"new": cmd_new, "run": cmd_run, "story": cmd_story, "book": cmd_book,
            "exams": cmd_exams, "fetch-books": cmd_fetch_books, "add-ai": cmd_add_ai,
            "words": cmd_words, "dictionary": cmd_dictionary, "english": cmd_english,
            "grounding": cmd_grounding, "add-listener": cmd_add_listener, "ready": cmd_ready,
            "ask": cmd_ask, "verify-claim": cmd_verify_claim, "check-source": cmd_check_source,
            "meaning": cmd_meaning, "move-brain": cmd_move_brain, "grow-brain": cmd_grow_brain}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
