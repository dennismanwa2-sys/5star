# 5star — AI Civilization Sim

A Python simulation that starts with one founder bot, Adam, in a stone age world.
The main bot discovers everything itself (fire, tools, language). Nobody hands it
inventions; the world only has rules.

- **CLAUDE.md**: the project plan, principles, terms and open decisions.
- **HISTORY.md**: the conversation that led to the plan, entry by entry.

## Run it (Windows, Python 3.10+, nothing to install)

```
python -m sim new                 # make a new random world (saved in saves/)
python -m sim run --view          # run it; open http://localhost:8765 in Chrome
python -m sim run --until 07:00   # run until 7am, then save and stop (bedtime)
python -m sim story               # print the history log
python -m sim book                # print Adam's knowledge book
python -m sim words               # Adam's word memory, reading level, skill library
python -m sim ready                           # is Adam ready for a partner? (7 checks)
```

`run` saves every 1000 ticks and when it stops (Ctrl+C included), and the next
`run` resumes from there. `--speed 20` slows it to 20 ticks per second so you
can watch. Without it, it runs as fast as the laptop allows.

## What's in version 0.1

- **World**: random island with ocean (salt), sand, soil, clay and rock. Rivers
  and lakes (fresh) aren't placed: rain runs downhill, fills dips into lakes, and
  carves rivers that join and find their own way to the sea. Hidden flint (stones that spark) and hidden metals underground.
  Day/night, four seasons, temperature, rain, summer storms with lightning that
  can start fires. Grass, bushes and trees grow, dry out, spread and burn. Bush fruit
  can be safe or poisonous, with different colours in every world, and it rots. Trees drop sticks.
- **Adam**: hunger, thirst, warmth, energy, health, sickness, lifespan, random
  traits (curiosity, bravery), two hands, an empty skill library.
- **Basic actions**: move, grab, hit, drop, combine, eat (plus rest). The world rules
  decide the results. Some examples:
  - Two spark stones hit together can make a spark.
  - A spark on dry grass starts a fire.
  - A dry stick held into a fire catches fire.
  - Hard stones hit together can chip a sharp edge.
  - Ocean water makes you sick.

  None of these is a button; they happen only if the bot does the right things.
- **Senses**: bots see numbers only (colours, sizes, hardness), never names. Poison and
  sparks can't be seen; they have to be found out.
- **History log**: firsts (first drink, first spark, first fire...), births, deaths,
  and the first lightning fire.
- **Viewer**: map in Chrome. Click a bot to see its needs and life story.

- **Bad dreams**: when Adam's body fails, he doesn't know he died. He wakes up
  where that life began, with the same brain, a fuzzy memory of the dream and a feeling
  of fear. Lives are unlimited. The viewer shows his fear and a chart of how long each life lasted.

- **Learning brain** (`sim/learning.py`): Adam learns from how his body feels,
  with one part per feeling (thirst, hunger, warmth, energy, health, calm, curiosity),
  plus place memory and curiosity. Nothing tells him what water or fruit is.
  Compared with random button-pressing (`python -m sim new --brain random`):
  about half as many bad dreams, and the longest life goes from 5–10 days to about 95.
  He gets through spring and summer; **winter cold still kills him**. Fire or warmth is the next wall.

- **World model / knowledge book**: before every action Adam guesses what will
  happen, then checks; surprises make him curious and stick harder. See what he has
  figured out with `python -m sim book` or in the viewer.

- **Physics exams** every 30 days: his predictions about never-seen things vs reality
  (`python -m sim exams`).
- **Two books** (Faraday's lectures on fire and forces) left where he often goes. He
  can't read yet, so they show pictures of experiments while he holds them. Get the
  text with `python -m sim fetch-books`.

- **Chemistry**: everything is made of hidden elements and has a temperature. Heat
  turns sticks into charcoal or ash, clay into pottery, ore + charcoal into metal,
  and makes poison fruit safe, by general rules, no recipes.
- **AI-powered bot (optional)**: `python -m sim add-ai` adds a creature that thinks with
  Claude (needs `pip install anthropic` and `ANTHROPIC_API_KEY`). Limit its calls per
  night with `run --ai-calls 50`.

- **Talking and reading**: Adam can `ask` what a thing is called and `say` words. The
  teacher (your words, in `words.json`) answers only when asked, stops once a word is
  learned, and reminds him once when he starts forgetting. The books show him words,
  then letters, sentences and finally the real text as he gets better at reading.
  `python -m sim add-listener` adds a simple rule-based bot that picks up words too.

- **Skills**: steps that made a flash, fire, a sharper edge or a glow are saved and can
  be reused on purpose; his brain learns when that's worth it.

**Still to come:** animals, other bots,
digging, the canon event, and the moderator queue.

## Night schedule (Windows Task Scheduler)

Run it under the separate standard Windows user (see CLAUDE.md). Example: start at
23:00 every night, stop itself at 07:00:

```
schtasks /Create /TN "5star sim" /SC DAILY /ST 23:00 /TR "cmd /c cd /d C:\path\to\5star && python -m sim run --until 07:00 >> saves\night.log 2>&1"
```

In the task's settings, tick "Start the task only if the computer is on AC power".

## Tests

```
python -m unittest
```
