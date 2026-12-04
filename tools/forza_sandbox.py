"""Offline/sandboxed slow-teacher dialogue & makeshift-island testbed for Forza + Adam.

Never modifies C:\\Users\\denni\\5star\\saves\\world.json.gz: clones Adam's trained brain,
teacher state, and English model read-only into an isolated sandbox save/memory world.

Rules encoded for Forza:
  1. Humble wandering-craftsman persona; slow Socratic guidance, one small step at a time.
  2. Never reveal outside-world origin unless Adam explicitly asks ("where did you come from").
  3. Know when to stop: pause immediately when Adam is hungry, thirsty, cold, tired, hurt,
     afraid, sick, or asks to stop, and hand control back once the step is observed.
  4. Switchable island modes ("main_copy" or "mine" with rocky outcrops + ore stones + fuel)
     so Adam can discover materials and makeshift experiments with his own hands.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import books, bots, dialogue, engine, items as it, language, learning  # noqa: E402
from sim.brains import make_brain  # noqa: E402
from sim.world import GRASS, LAKE, ROCK, TICKS_PER_DAY  # noqa: E402

FORZA_INTRO = (
    "Hello, Adam. I am Forza, a quiet wanderer who watches how stones, fire, water, "
    "and dirt behave. We can test small things with what lies around us, one step at a "
    "time. Tell me what you want to try, and say when you want to rest or stop."
)

FORZA_ORIGIN_REPLY = (
    "You asked directly, so I will be honest: I came from beyond your island, sent by "
    "Dennis to walk beside you as a patient teacher while you explore and test things yourself."
)

_ORIGIN_TRIGGERS = (
    "where did you come from",
    "where are you from",
    "who sent you",
    "who are you",
)

_STOP_TRIGGERS = ("stop", "enough", "done", "later", "pause", "sleep")


class ForzaTeacher:
    """Stateful slow-teacher companion running strictly inside a sandboxed world."""

    def __init__(self, name="Forza", min_need=0.55, max_fear=0.15):
        self.name = name
        self.min_need = min_need
        self.max_fear = max_fear
        self.introduced = False
        self.origin_revealed = False
        self.stopped = False
        self.lessons_given = 0

    def introduce(self):
        self.introduced = True
        return FORZA_INTRO

    def resume(self):
        """Explicitly clear a latched stop when starting or resuming a lesson."""
        self.stopped = False

    def respond(self, world, adam_utterance=None):
        """Generate one calm, need-aware response grounded in Adam's live state."""
        adam = next(b for b in world.bots if b.is_main)
        if not self.introduced:
            self.introduce()

        if self.stopped:
            return {
                "action": "stopped",
                "reason": "already_stopped",
                "say": "We already paused for now — resume explicitly when ready to continue.",
            }

        needs = adam.needs()
        if not adam.alive or adam.sick > 0 or min(needs) < self.min_need or adam.fear > self.max_fear:
            self.stopped = True
            low = [n for n, v in zip(("hunger", "thirst", "warmth", "energy", "health"), needs) if v < self.min_need]
            reason = ", ".join(low) if low else ("sickness" if adam.sick > 0 else "fear")
            return {
                "action": "pause",
                "reason": f"safety_stop ({reason})",
                "say": f"Let's stop for now, Adam — tend to your {reason} first. I'll wait nearby.",
            }

        low_txt = (adam_utterance or "").strip().lower()
        if any(tok in low_txt for tok in _STOP_TRIGGERS):
            self.stopped = True
            return {
                "action": "stop",
                "reason": "student_requested",
                "say": "Alright, Adam. We will stop here whenever you wish.",
            }

        if any(trig in low_txt for trig in _ORIGIN_TRIGGERS):
            self.origin_revealed = True
            return {
                "action": "answer_origin",
                "reason": "explicitly_asked",
                "say": FORZA_ORIGIN_REPLY,
            }

        if low_txt:
            # Answer Adam's own question grounded strictly in his saved state, plus a slow next nudge.
            res = dialogue.reply(world, adam_utterance, require_known_words=False)
            self.lessons_given += 1
            if "mine" in low_txt or "ore" in low_txt or "gold" in low_txt or "metal" in low_txt:
                nudge = (
                    "Look at those heavy rust-tinted stones by the rock ridge: warm wood burns to "
                    "coal in a hand fire, and only extreme heat fuses clay or frees shiny metal from ore."
                )
            else:
                nudge = "Try touching and testing just one piece in reach, then notice how it changes."
            return {
                "action": "teach_step",
                "reason": res.get("intent", "dialogue"),
                "adam_state_reply": res.get("reply"),
                "say": f"{res.get('reply', '')} {nudge}".strip(),
            }

        # Proactive gentle Socratic observation when Adam hasn't spoken yet.
        self.lessons_given += 1
        reading_lvl = getattr(adam.brain, "reading", {}).get("level", 0) if adam.brain else 0
        if reading_lvl >= 4:
            prompt = (
                "Notice what lies near us — dry grass, stones, sticks, and dark heavy ore by the rock. "
                "Pick one question at a time: what happens if you strike two spark stones over dry grass?"
            )
        else:
            prompt = "Take your time looking around first — touch stone, grass, and water to see what each does."
        return {
            "action": "guide",
            "reason": "proactive_slow_step",
            "say": prompt,
        }

    def drill_vocab(self, world, max_prompts=2):
        """Prompt Adam to name reachable un-learned or fading words cleanly via world rules."""
        if self.stopped:
            return []
        adam = next(b for b in world.bots if b.is_main)
        if adam.brain is None or not hasattr(adam.brain, "words"):
            return []

        teacher_rec = world.teacher.get(str(adam.id), {})
        cands = []
        for h in (0, 1):
            if adam.hands[h] is not None:
                cands.append(("hand", ("hand", h, adam.hands[h]), "item",
                              bots._thing_features(world, "item", 0, adam.hands[h])))
        for kind, i, thing in bots.reach(world, adam):
            if kind in ("ground", "bot"):
                continue
            cands.append((kind, (kind, i, thing), kind, bots._thing_features(world, kind, i, thing)))

        drills = []
        seen_words = set()
        # Sort so words not yet learned come first, then fading/overdue words.
        prioritized = []
        for _, tgt, wkind, feats in cands:
            word = language.true_name(world, tgt)
            if not word or word in seen_words:
                continue
            rec = teacher_rec.get(word, {})
            learned = bool(rec.get("learned", False))
            overdue = learned and (world.tick - rec.get("last", 0) > language.REVIEW_AFTER
                                   or (word in adam.brain.words.words
                                       and adam.brain.words.strength(word, adam.brain.steps) < 0.75))
            if learned and not overdue:
                continue
            seen_words.add(word)
            heard_cnt = adam.brain.words.words.get(word, {}).get("heard", 0)
            priority = (0, -heard_cnt) if not learned else (1, -heard_cnt)
            prioritized.append((priority, word, tgt, wkind, feats))

        prioritized.sort(key=lambda row: row[0])
        for _, word, tgt, wkind, feats in prioritized[:max_prompts]:
            desc = learning._thing_desc(wkind, feats)
            adam.brain.hear("Forza", "What do you call that right there?")
            recalled = adam.brain.words.recall(wkind, desc, adam.brain.steps)
            if recalled and recalled[0] == word:
                adam.brain.words.use(recalled[0], adam.brain.steps)
                language.on_say(world, adam, recalled[0], tgt)
                outcome = "locked_in_or_reinforced"
                said = recalled[0]
            else:
                said = recalled[0] if recalled else None
                if said:
                    language.on_say(world, adam, said, tgt)
                language.on_ask(world, adam, tgt)
                adam.brain.words.hear(word, wkind, desc, adam.brain.steps)
                adam.brain.see_label(word, language.write(world, word))
                outcome = "taught_from_sight"
            rec_after = world.teacher.get(str(adam.id), {}).get(word, {})
            drills.append({
                "word": word,
                "said": said,
                "outcome": outcome,
                "correct_uses": rec_after.get("correct", 0),
                "learned": bool(rec_after.get("learned", False)),
            })
        return drills


def _same_path(a, b):
    return os.path.normcase(os.path.realpath(os.path.abspath(a))) == os.path.normcase(
        os.path.realpath(os.path.abspath(b))
    )


class GPTTeacher(ForzaTeacher):
    """Pattern-guide persona: predict, change one variable, then compare outcomes."""

    def introduce(self):
        self.introduced = True
        return (
            "Hello, Adam. I am GPT. We can learn by making a small prediction, changing "
            "one thing at a time, and noticing what actually happens. You choose the "
            "experiment; tell me whenever you want to pause."
        )

    def respond(self, world, adam_utterance=None):
        result = super().respond(world, adam_utterance)
        if result["action"] == "answer_origin":
            result["say"] = (
                "You asked directly, so I will be honest: I came from beyond your island "
                "to help you notice patterns. You choose what to explore and test."
            )
        elif result["action"] in ("guide", "teach_step"):
            result["say"] = (
                "Let's make one small prediction, change one thing, and watch what happens. "
                "What do you think will change?"
            )
        return result


def clone_adam_into_sandbox(src_save, dst_save=None, mine_island=False, seed=71, teacher_name="Forza"):
    """Copy Adam's trained brain/teacher/english read-only into an isolated sandbox world."""
    if dst_save:
        from sim import english as eng_mod
        if _same_path(src_save, dst_save) or _same_path(eng_mod.path_for(src_save), eng_mod.path_for(dst_save)):
            raise ValueError(f"Sandbox output path must differ from source save: {src_save}")
    src_w = engine.load(src_save)
    src_adam = next(b for b in src_w.bots if b.is_main)

    if mine_island:
        w = engine.new_world(seed, size=48, brain=src_adam.brain_kind)
        dst_adam = next(b for b in w.bots if b.is_main)
        dst_adam.brain_state = json.loads(json.dumps(src_adam.brain_state))
        dst_adam.brain = None
        w.teacher[str(dst_adam.id)] = json.loads(json.dumps(src_w.teacher.get(str(src_adam.id), {})))
        w.english = getattr(src_w, "english", None)
        _build_makeshift_mine_zone(w, dst_adam)
    else:
        w = engine.World.from_dict(json.loads(json.dumps(src_w.to_dict())))
        w.english = getattr(src_w, "english", None)
        dst_adam = next(b for b in w.bots if b.is_main)

    teacher_bot = next((b for b in w.bots if b.name == teacher_name), None)
    if teacher_bot is None:
        teacher_bot = engine.add_ai_bot(w, name=teacher_name)
        # Place the teacher calmly within hearing range of Adam.
        for dx, dy in ((2, 0), (0, 2), (-2, 0), (0, -2), (1, 1)):
            nx, ny = dst_adam.x + dx, dst_adam.y + dy
            if w.inside(nx, ny) and w.walkable(w.idx(nx, ny)):
                teacher_bot.x, teacher_bot.y = nx, ny
                break

    if dst_adam.brain is None:
        dst_adam.brain = make_brain(dst_adam)
    if mine_island and hasattr(dst_adam.brain, "places"):
        # Reset old island coordinates (e.g. 96x96 coords) so Adam explores the new 48x48 island fresh.
        dst_adam.brain.places = [[] for _ in dst_adam.brain.places]
        if hasattr(dst_adam.brain, "visits"):
            dst_adam.brain.visits = {}
    if w.english is not None:
        dst_adam.brain.english = w.english

    if dst_save:
        engine.save(w, dst_save)
        from sim import english as eng_mod
        ep_src = eng_mod.path_for(src_save)
        ep_dst = eng_mod.path_for(dst_save)
        if os.path.exists(ep_src) and os.path.abspath(ep_src) != os.path.abspath(ep_dst):
            shutil.copy2(ep_src, ep_dst)
    return w


def _build_makeshift_mine_zone(world, adam):
    """Shape a rocky ridge + ore/flint/fuel/clay/water zone around Adam using native world tiles/items."""
    ax, ay = adam.x, adam.y
    for dx, dy in ((-2, -2), (-1, -2), (0, -2), (1, -2), (-2, -1)):
        if world.inside(ax + dx, ay + dy):
            i = world.idx(ax + dx, ay + dy)
            world.ground[i] = ROCK
            world.plant[i] = 0
            world.add_item(i, it.stone(world, flint=False, ore=True))
    # Nearby dry grass, flint stones, sticks, clay, and fresh water so experiments are physically possible.
    spots = [(ax + 1, ay), (ax, ay + 1), (ax + 1, ay + 1), (ax - 1, ay + 1)]
    for idx_s, (sx, sy) in enumerate(spots):
        if not world.inside(sx, sy):
            continue
        si = world.idx(sx, sy)
        if world.ground[si] in (0, 1, 2):  # avoid placing on water
            world.ground[si] = 4  # SOIL
        if idx_s == 0:
            world.set_plant(si, GRASS)
            world.dry[si] = 1.0
            world.add_item(si, it.stone(world, flint=True))
            world.add_item(si, it.stone(world, flint=True))
        elif idx_s == 1:
            world.add_item(si, it.stick(world, 1.0))
            world.add_item(si, it.stick(world, 1.0))
        elif idx_s == 2:
            world.add_item(si, it.lump(world, "clay"))
            world.add_item(si, it.stone(world, flint=False, ore=True))
        elif idx_s == 3:
            world.ground[si] = LAKE
    # Also ensure a small hearth fire and safe fruit are reachable for fire/food vocab & tests.
    hearth = (ax - 1, ay)
    if world.inside(*hearth):
        hi = world.idx(*hearth)
        if world.ground[hi] not in (0, 1, 2):
            world.ground[hi] = 4
            world.fires[hi] = 0.85
            world.add_item(hi, it.stick(world, 1.0))
    snack = (ax, ay - 1)
    if world.inside(*snack):
        fi = world.idx(*snack)
        if world.ground[fi] not in (0, 1, 2):
            world.add_item(fi, it.fruit(world, False, world.safe_hue))


def run_sandbox_session(src_save="saves/world.json.gz", out_save=None, mine_island=True, ticks=96,
                        drill_vocab=False, teacher_name="Forza"):
    """Run a sandboxed teacher session with either Forza or GPT persona rules."""
    w = clone_adam_into_sandbox(
        src_save, dst_save=out_save, mine_island=mine_island, teacher_name=teacher_name
    )
    adam = next(b for b in w.bots if b.is_main)
    teacher_bot = next(b for b in w.bots if b.name == teacher_name)
    teacher = GPTTeacher() if teacher_name.lower() == "gpt" else ForzaTeacher(name=teacher_name)

    transcript = []
    # Introduction is delivered only inside the isolated world.
    intro = teacher.introduce()
    transcript.append({"speaker": teacher_name, "action": "introduce", "say": intro})
    if teacher_bot.brain is None:
        teacher_bot.brain = make_brain(teacher_bot)
    w.log(f'{teacher_name} said: "{intro}"', who=teacher_bot.id, kind="say")
    adam.brain.hear(teacher_name, intro)
    adam_intro_reply = dialogue.reply(w, intro)
    transcript.append({"speaker": "Adam", "intent": adam_intro_reply["intent"], "say": adam_intro_reply["reply"]})

    # 2. Gentle Socratic turns interleaved with real sim ticks & makeshift mine inquiry.
    with patch.object(books, "BOOK_EXPERIMENTS", True):
        books.ingest_source(
            w,
            "Hitting stone with stone makes spark. Putting stick into fire makes glow.",
            source=f"{teacher_name}Lesson",
        )
        turn1 = teacher.respond(w)
        transcript.append({"speaker": teacher_name, **turn1})

        vocab_drills = []
        if drill_vocab and not teacher.stopped:
            for _ in range(max(1, language.LEARN_AFTER + 1)):
                vocab_drills.extend(teacher.drill_vocab(w, max_prompts=8))

        for _ in range(max(1, ticks // 2)):
            engine.step(w)

        if not teacher.stopped:
            turn2 = teacher.respond(w, "where is ore and how does stone make metal in fire")
            transcript.append({"speaker": "Adam_prompt_and_" + teacher_name, **turn2})

        if drill_vocab and not teacher.stopped:
            vocab_drills.extend(teacher.drill_vocab(w, max_prompts=4))

        for _ in range(max(1, ticks // 2)):
            engine.step(w)

        if not teacher.stopped:
            turn3 = teacher.respond(w, "stop for now")
            transcript.append({"speaker": teacher_name + "_stop", **turn3})

    if out_save:
        engine.save(w, out_save)

    ore_nearby = sum(
        1
        for dx in range(-3, 4)
        for dy in range(-3, 4)
        if w.inside(adam.x + dx, adam.y + dy)
        for item in w.items.get(w.idx(adam.x + dx, adam.y + dy), ())
        if item.get("comp", {}).get("rust", 0) > 0 or item.get("kind") in ("metal-bearing lump", "metal")
    )
    learned_words = sorted(wd for wd, r in w.teacher.get(str(adam.id), {}).items() if r.get("learned"))
    return {
        "mine_island": mine_island,
        "adam_day": w.tick // TICKS_PER_DAY,
        "adam_reading_level": adam.brain.reading.get("level", 0) if adam.brain else 0,
        "english_tokens": getattr(w.english, "tokens", 0) if getattr(w, "english", None) else 0,
        "ore_lumps_nearby": ore_nearby,
        "learned_words_count": len(learned_words),
        "learned_words": learned_words,
        "vocab_drills": vocab_drills,
        "teacher_name": teacher_name,
        "origin_revealed": teacher.origin_revealed,
        "stopped_cleanly": teacher.stopped,
        "transcript": transcript,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", default="saves/world.json.gz")
    ap.add_argument("--out", default="")
    ap.add_argument("--mine", action="store_true", help="switch sandbox copy onto a rocky makeshift mine island")
    ap.add_argument("--drill-vocab", action="store_true", help="run spoken vocab lock-in drills with the selected teacher")
    ap.add_argument("--teacher", choices=("Forza", "GPT"), default="Forza", help="sandbox teacher persona")
    ap.add_argument("--ticks", type=int, default=96)
    a = ap.parse_args()
    res = run_sandbox_session(
        a.save, out_save=a.out or None, mine_island=a.mine, ticks=a.ticks, drill_vocab=a.drill_vocab,
        teacher_name=a.teacher
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
