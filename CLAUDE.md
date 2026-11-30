# Candidate 8 integration review (November 30, 2026)
This section supersedes older experimental status below. Local branch review/candidate-8
is a real descendant of published1b0b29cd10c75619b99114995269948e200ed5c2. Reviewed C8 code
is staged with MATCHED_TIMELAPSE=False and CONDITIONAL_CONTEXT=False. No push, live install,
activation, saved-model replacement or8-hour run authorized by this preparation.
35 focused tests passed. Separate copies of both actual world saves load/roundtrip, hydrate
brains, preserve English and match the published baseline after one OFF tick. Originals'
world/English/position hashes unchanged. notes/C8_INTEGRATION_REVIEW.md records evidence.
GPT light code/review; Forza owns full validation. Keep checkpoint in Drive current and
use a fresh GPT chat at next review; discover only needed detailed reference sections.

# AI Civilization Sim — Project Plan

## What this is
A simulation that runs on Dennis's laptop. It starts with one founder bot ("Adam")
in a stone age world. The main bot discovers everything itself (fire, tools,
language) and gets smarter over time. Nobody adds discoveries for it.
Long-term goal: the main bot's knowledge can later move into a real-world body
(sim-to-real).

## Core principles
- Discovery, not given: the world has rules, but no ready-made inventions. Fire only
  happens if a bot does the right steps under the world rules.
- Its own brain: the main bot runs on a learning brain that it grows itself, not a
  borrowed AI-powered brain.
- Nothing hand-placed: features come from processes, not from Claude placing them.
  Rivers and lakes come from rain running downhill (sim/water.py); the same goes for
  anything added later (soil from erosion, forests from seeds spreading, etc.).
- A different world, not a copy of ours: the world rules can differ from Earth so the
  world becomes its own place, like another planet.
- Dennis is the moderator: any real code a bot writes goes into a moderator queue and
  Dennis approves it before it goes live.

## Where it runs
- Hardware: ASUS Zenbook, no separate GPU. This is enough for the first version.
  World, rules and rule-based brains run on the CPU.
- It's a Python program on the laptop (not Roblox, not Minecraft).
  - Roblox was dropped because servers close when empty, idle players get kicked
    after about 20 minutes, and automated accounts may break Roblox rules.
  - Minecraft was dropped because it's a block world, and Dennis wants real-world-like rules.
- Night schedule (Windows Task Scheduler):
  - Night, while plugged in: the sim runs.
  - Morning: it saves, then sleeps ("bedtime").
  - Rest tasks after shutdown: back up the save, encrypt files, clean up logs.
- Separate Windows user: the sim runs under its own standard (NOT administrator)
  Windows user, never Dennis's user, and it never gets access to his files. A virtual
  machine is a later option for stronger walls.
- If the bot ever gets an email, Dennis creates it (bots can't make accounts themselves).

## How the program works
1. World: a 2D top-down map, stored as data. The world rules live here.
2. Bots: data plus a brain (name, age, needs, traits, memories, skill library).
3. Time loop: each loop is one tick. Every tick, bots act, the world rules decide
   what happens, needs/age/birth/death update, and important things go in the
   history log.
4. Saving: the whole world saves to a file regularly, and a run resumes where it left off.
5. Viewer: a simple window or Chrome page that draws the map. Click a bot to see
   its life story.

## Starting world (ingredients only; the layout is randomly generated)
- Ground: soil, rock (hard, sharp, some give sparks), sand, clay; hidden metals underground.
- Water: ocean at the edges, rivers, lakes. Fresh water is drinkable, salt water makes bots
  sick and thirstier (Nov 19; before, a sip helped thirst a little, which baited Adam).
  Water in reach shows its colour and waves (sea has waves, lakes are calm). Water flows downhill, floods and dries up.
- Air/weather: temperature (time of day, season, height), wind, clouds, rain,
  storms, lightning (which can start fires on its own).
- Sun: day/night and seasons.
- Plants: grass, bushes, trees. They grow, spread and die. Some fruit is safe and some is
  poisonous, and fruit rots (and browns as it does, from half its fresh time on). Dry plants burn.
- Animals: small prey, bigger animals that fight back, fish, predators. They breed and move
  around with the seasons.
  Built Nov 24 (sim/animals.py, HISTORY 76-78; animals.ANIMALS on): grazers ("deer"),
  hunters ("wolf"), fish. They age, get hungry, breed in spring/summer, die of hunger, age
  or being caught; young inherit size/speed/wariness/colour with small random differences
  (natural selection free to happen). Balance comes from general rules: crowding, hunter
  territory, cover among bushes/trees, carrion, hunters fishing when prey is scarce, mate
  seeking, and newcomers walking in over thick sea ice in winter while a kind is scarce.
  4 years on 5 islands: all kinds last, in waves. Adam senses creatures as "someone", can
  hit them (a blow that kills leaves meat: raw makes sick, cooking makes safe; and a hide:
  warm to wear) and grab fish; wolves bite when starving or after being hit.
  `python tools/eco_test.py 1440` runs the ecosystem alone. Old saves get no animals at
  start (grazers/hunters arrive over sea ice).
- Winter physics (Nov 24, HISTORY 74; world.WINTER_PHYSICS): fresh water freezes below 0,
  sea below -4; thick ice walkable, no drinking through ice, hitting ice with something hard
  breaks a hole (and a piece loose); snow falls below 0, piles up, melts; ice/snow can be
  eaten (a little thirst, chills). Seen by Adam; "ice"/"snow" words; winter exam questions.
  Makes winter a third deadlier ("thirst and cold"); Dennis to decide main world vs
  training island first.
- Frost weathering (Nov 24, HISTORY 77; world.FROST_WEATHERING): freezing breaks stones off
  bare rock; they roll downhill and rivers carry them down (max 600), so stones (and
  spark stones) reach the low land where he lives. Gave him his first reed fibre.
- Reeds (Nov 23, Dennis): tall stringy plants on wet ground next to fresh water; they
  sprout and spread along the water by themselves and die if the water goes. General
  rules (sim/items.py): pounded with something hard, a stringy thing splits into fibre;
  loose fibres held together twist into cord, 4+ into cloth (worn: keeps in more warmth
  than a grass bundle, less when wet); wet stems held together as a layer and pounded
  mat into one flat piece that dries (on the ground, ~a week) into a pale sheet (for
  marking later). First fibre/cord/cloth/sheet is logged ("Craft: the first ...") and
  counts as a new material for `sim ready`. Switch: world.REEDS.
- Founder (Adam): spawns at a random spot and knows nothing (no words, tools or fire). Has
  needs (hunger, thirst, warmth, energy), a lifespan, random traits (curiosity,
  bravery) and an empty skill library.
- Hidden: the canon event file (encrypted).

## Bots and brains
- Main bot (the founder): the ONLY bot with a learning brain. It gets most of the
  laptop's power, so its brain can be big.
- Everyone else: rule-based brains. They eat, sleep, work, have kids, copy skills
  they see the main bot use, and follow whoever is strongest. They're cheap, so the world stays fast.
- Reason: running a learning brain for every bot slows the sim down as it grows.
  Dennis only wants the main bot to be smart (a ruler, like the timekeeper figure in Loki).

## The learning brain (version 1, sim/learning.py)
- Reinforcement learning, pure Python, no borrowed AI. Under 1,000 numbers for now;
  a bigger neural network can replace it later with the same decide/feedback methods.
- One "head" per feeling: hunger, thirst, warmth, energy, health, calm, curiosity.
  Each head learns from experience which actions make its feeling better. To choose,
  the heads vote, weighted by how urgent each feeling is (Hybrid Reward Architecture).
- Senses are numbers only (colours, sizes, hardness). Senses saturate (0..1).
- Built-in abilities, not knowledge: place memory (where a need got better) and
  curiosity (new outcomes and new places feel a little good, scaled by the curiosity trait).
- Results (Nov 16): vs the random brain, about half as many bad dreams, longest life
  about 95 days vs 5–10. He learned to drink and lives through spring/summer.
  Winter cold now kills him every year: fire or warmth is the next wall to beat.
- About 380 ticks/sec on CPU, roughly 900 sim years per 8-hour night (old brain, young
  world; the neural brain in this container: ~230 new, ~180 at day 800 after the Nov 21 fix).

## Understanding physics: the world model (sim/worldmodel.py)
- Before every action, his brain automatically guesses what will happen, then checks.
  Claude built the habit of guessing; every guess comes from his own experience.
  World rules stay hidden in code; he only sees results.
- He can notice: things moving in/out of his hand, appearing/disappearing, flashes,
  fire starting, edges getting sharper, held things glowing, feeling sick, and each need.
- He guesses from looks (hard, sharp, colour, size), so learning carries over to
  things he has never touched. That carry-over is what the physics exams will test.
- Surprise feels interesting (curiosity), so he's drawn to experiments he can't predict.
  No restrictions on experiments; mistakes = wrong guesses and bad dreams.
- Surprising events that DID happen stick harder, and he replays surprising
  memories (more while resting). Real brains do both.
- Knowledge book: his experiments in words for Dennis (`python -m sim book`, viewer).
- Results (Nov 18), on his own:
  - object permanence
  - rotten food makes him sick
  - knapping: stone on stone sharpens an edge (predicts 26%, real about 30%)
  - stone-and-stick bundles hit together flash; he made his first fires on 1 of 4 worlds
  - he doesn't yet expect plain stones to spark; discovery depends on luck and on the world
- Rivers carry pebbles (including spark stones) down from rocky land, so stones
  reach where he lives (a natural process, part of sim/water.py).

## Physics exams (sim/exams.py, sim/experiments.py)
- Every 30 sim days: 10 experiments with things he has never touched (new spark
  stones, plain stones, dry vs wet grass, stick into fire, safe/poison fruit colours,
  fresh vs sea water). His brain is asked what it expects (read only, never trained),
  then each experiment runs 30x in a tiny scratch world to see what really happens.
  The real world is never touched. Score 100 = expectations match reality; "newborn"
  = a brain expecting nothing (about 40).
- Results (Nov 18, 625 days, 3 worlds): scores 51–71 vs newborn ~40. Best: stick into
  fire (expects 90–95%, real 100%), knapping (expects ~20%, real ~20%). Mistakes are
  his own, e.g. expecting sparks to light WET grass (53%, real 0%).
- `python -m sim exams` shows results.

## The two books (sim/books.py): Dennis's deliberate exception
- Michael Faraday, "The Chemical History of a Candle" (1861) and "On the Various
  Forces of Nature" (1860): lectures for young people. Texts (Nov 19) come from Dennis's
  own copies, not Gutenberg: candle = his PDF (Hammack & DeCoste 2016 edition; only
  Faraday's 5 lectures kept, not their modern guides, which teach modern chemistry);
  forces = his 240 page photos of the 1894 edition, read with Tesseract OCR (6 lectures
  + lighthouse lecture; ~33,600 words). See books/README.md, tools/book_ocr.
- From day 3 each book is left on the spot he has walked on most lately. If he hasn't
  picked it up within 3 days, it moves to another often-visited spot. Never forced.
  Once picked up it's an ordinary thing: carry, drop, lose, or burn it.
- He can't read yet, so he gets the PICTURES: while holding a book, every 4 ticks a page
  shows an experiment from this world's rules on the book's topic; his brain learns
  from watching it, and surprising pictures are interesting. The real text is kept
  in books/*.txt for when he can read.
- Results: he picked up both books on all 3 test worlds (day 3 to day 46). On one
  world his spark prediction matched reality after he started looking at the forces book.

## Chemistry (sim/chemistry.py)
- This world's own periodic table, hidden from Adam: flare (burns fast with flames),
  ember (burns slow and very hot), mist (water), grit (earth/stone), rust (metal locked
  in rock), metal, brine (salt). Every thing is a mix of these, by amount, plus a
  temperature. He only senses what they make a thing look/feel like (incl. how warm).
- General rules only (no recipes): things warm toward their surroundings; mist dries
  above 100°; dry burnables catch above 260° (flare burns on its own, ember only while
  very hot); burnt-out stuff leaves ash; clay above 650° long enough fuses hard; above
  950° rust + ember in the same thing gives metal; heat breaks down fruit poison.
  A fire is as hot as what burns in it: grass ~550, wood ~750, charcoal ~1100.
- So, discoverable: charcoal (a stick burning out in hand), ash, dried clay, pottery
  (clay in a wood fire), metal (ore + charcoal mixed, in a charcoal fire), cooked
  (safe) fruit, warm stones to hold in winter. New ability: scoop a handful of ground
  (clay, sand, soil). Hot things hurt to hold, except long things (cool end).
- Fallen sticks/grass rot away in about 2 months (keeps the world from filling up).
  Dropped handfuls of loose sand/soil/clay blend back into the ground in about 10 days
  (Nov 21; fired clay stays). Before, sand piled up where he lives (63 handfuls on one
  tile by day 800) and slowed the sim 4-5x, since he weighs every thing within reach.
- First appearance of each material is logged ("Chemistry: the first charcoal ...").
- Tests: tests/test_chemistry.py proves each reaction is reachable by the rules alone.
- Results (Nov 18, 3 worlds × 625 days): see HISTORY.md entry 40.

## AI-powered bot (sim/aibot.py): Dennis's experiment
- `python -m sim add-ai --name Nova` puts a creature with a borrowed brain (Claude)
  a few steps from where Adam wakes. Same body, needs, physics and chemistry.
- About once a sim day (or when a need gets urgent) it gets its situation in plain
  words and answers with a plan of basic actions, a private note, and optional speech.
  Between thoughts it runs on simple habits. Speech is logged and heard by bots within
  7 tiles (Adam can't understand words yet).
- Told to stay inside this world (never explain anything from outside it). A borrowed
  brain can still be persuaded; that's the experiment. Everything it plans/says is logged.
- Cost control: `python -m sim run --ai-calls N` (default 50 per run). Model from
  SIM_AI_MODEL (default claude-opus-5-5; claude-haiku-5-5 is about 40x cheaper),
  effort from SIM_AI_EFFORT (default low). Server-side refusal fallback is on.
- Needs ANTHROPIC_API_KEY on the laptop. Cloud sessions can't hold Anthropic keys as
  network secrets (only as a plain environment variable everyone in the env can read).
- With no key or once the budget is used up, it lives on habits alone.

## Talking and reading (sim/language.py, words.json)
- Basic actions: `say` (one word from his word memory, while looking at a thing),
  `ask` (look at a thing: "what's that?"). `hear`: words said within 7 tiles, or by the
  teacher to him. Curiosity drives asking (a new word is a surprise and feels interesting).
- Word memory (in Adam's own brain, grounding): word -> what the thing looked like to him,
  in his own senses. Saved on first hearing. Tracks times heard/used and last use; fades
  unless used, practice slows fading; a fading word can come out wrong.
- The teacher (Dennis's voice; words from words.json, which Dennis edits: those words
  become the world's language): only answers `ask`; a correct use = saying the right word
  while looking at the right thing; learned after 3 correct uses, then it stops saying it.
  Spaced repetition: a learned word unused for 15 days and then used wrong gets said ONCE.
  After a correct use of a not-yet-learned word it says "yes" (praise; null in words.json
  turns it off; added because alone, saying a word otherwise gets him nothing).
- Signaling: rule-based listener brain (sim/rulebrain.py): links sounds to what it looks
  at, repeats sounds that worked, goes toward/away from things whose words it linked to
  good/bad, drops a held thing when a nearby creature names it. Not in the world unless
  Dennis runs `python -m sim add-listener` (milestone: Adam first). The AI bot also hears.
  Dennis's test (HISTORY 42) showed ~4x more bad dreams with Eve on one island, but over
  8 islands (HISTORY 43) she's neutral to slightly helpful (138-140 vs 152 bad dreams).
  Single-island comparisons mislead: compare over several islands.
  Listener v2 rules: walks to water/food it sees, remembers where it drank, avoids water
  that made it sick, searches in straight lines, rests when exhausted, follows others,
  carries fruit, shares what a nearby creature names, asks the teacher, warns near
  things that hurt it. Lives 13-53 days on most islands (dies of hunger). Sharing hasn't
  happened yet in tests. Main world stays Adam-only for now (Dennis's milestone).
- Skill library: when his own action makes a flash, fire, sharper edge, glow, or (with
  fire) a change, the steps are saved, named by kinds of things (no colours); marked
  "copied from a book picture" if a picture showed the same thing first.
- Reading levels (his own skill, never by time): 0 pictures; 1 picture + one written word
  he already knows; 2 letters (each world has its own letter shapes; he links shapes to
  sounds; simplification: one letter = one sound); 3 short sentences ("stone hit stone
  spark"), scored by predicting the picture from the sentence alone; 4 the real book text,
  sounded out (words in his word memory count as understood).
- World dictionary (Nov 23, Dennis; sim/dictionary.py): when a thing is within reach its
  name from words.json comes to mind by itself (one name per 8 ticks, the same one once a
  day), linked in his word memory like a teacher answer; he still has to say it right to
  learn it. Under each name only his own experience gets written (what he did, what
  happened); avoided things stay "seen N times". No definitions (no Earth knowledge; a
  real dictionary only once he can read, as a library book, Dennis's call).
  `python -m sim dictionary`. Reed things (reed, fibre, cord, cloth, sheet) have no names
  in words.json yet: Dennis's choice.
- Teacher names what happens (Nov 23, HISTORY 72; language.NARRATE): right after his own
  action causes an event (spark, burn, sick, hurt, glow, sharp, change, full, drink, warm),
  the teacher says its word until learned; he can say an event word about what just
  happened (within 3 ticks) and is judged like a thing word. words.json now names 33
  things (Claude picked the reed/cloth/char names; Dennis can change them). Result on 6
  islands: 74 vs 64 words learned, 105 vs 121 bad dreams. Word investigation (HISTORY 71):
  he had simply run out of named things to learn.
- Everyday writing (Nov 24, HISTORY 79; language.EVERYDAY_WRITING): the teacher's words and
  names that come to mind are seen written; from reading level 3, short written sentences
  about what his action just caused. Result: level 4 on 4 of 4 islands by day 60 (before:
  level 1-2, since he almost never held a book). He can sound out any word but understands
  only his ~20 words; the level 3->4 test is easy. Next limit: vocabulary.
- Real English (Nov 24, Dennis: "train him on real English"; sim/english.py): curriculum
  step 1, TinyStories (simple children's stories; knowledge given from outside his world,
  as the plan says). A new part of his brain learns English from nothing by guessing the
  next word (numpy; 8,000 words; ~2.7M numbers), saved next to his world save
  (saves/world.english.npz; back it up with the save). On the laptop:
  `python tools/get_english.py` (downloads ~2 GB to data/, not in git), then
  `python tools/train_english.py --hours 8` (resumable; ~110M words a night on one core,
  one pass over the stories in 2-4 nights). `python -m sim english` shows guesses, how much
  of Faraday's books he'd understand, and which story words sit closest to his world's
  words. Story words he has read 50+ times count as understood when he reads the books.
  Sentence test made honest (Nov 24): only words before the result count for level 4.
- Winter work paused (Nov 24, Dennis): ice/snow off (world.WINTER_PHYSICS = False), normal
  seasons stay. Later, once he can speak, put him through a winter to feel and understand it.
- History log (first time per word): heard, said, learned, read; plus reminders,
  reading levels, skills. `python -m sim words` shows it all.
- Results (Nov 18, 3 worlds x 625 days): about 10 words learned per world ("tree",
  "bush", "grass", "dirt", "stone", "fruit", "water", "sea", "stick", "clay"...);
  8–15 teacher reminders per world; first words read by sight on day 24 (world 5), reading
  level 2 there, level 1 elsewhere. No sentences or Faraday text yet.

## Using skills (sim/learning.py)
- A saved skill keeps a recipe in his own terms: the step that worked (act + kind of
  thing: type, hard?, woody?, colour) plus the grabs just before it that fetched its things.
- "Use a skill" is one of his choices whenever any of its steps can be done here. His
  brain learns when that pays off (e.g. warmth when cold). It also senses each skill's
  own track record (how often it worked when he used it). Once chosen, he does the steps
  in order, skipping ones already done; if the last step can't be done, he gives up.
- Colour matters when repeating (spark stones look different), not in skill names.
- What a skill did for him: for 24 ticks after using one, his brain notes how each
  feeling changed; "this skill helped with what I feel now" is a sense when choosing.
- Bigger skills (skills built from skills): if right after a skill, a step that uses
  what it made or used (the fire, or what's in hand) makes a feeling better, both are
  saved as one bigger skill ("warmer <- [a flash <- ...] then hit fire with stick").
  One level for now (built skills don't grow further). Unrelated steps (e.g. drinking
  after a spark) don't count.
- Place memory now records warm spots (warmth returns slowly, so a smaller gain counts).
- Logged: first use on purpose, when it works (1x/10x/100x), fire made on purpose
  (milestone at 2x).
- Results (Nov 18, 4 islands x 625 days): on world 42 he made fire on purpose 11 times
  (milestone "fire on purpose more than once" reached on day 231); his best flash skills
  work about half the time (47/98, 39/71). Worlds 5 and 2: never discovered sparks, so
  no fire skills. No winter survived yet (longest life 75-95 days): making fire isn't
  enough, he'd have to stay by it and keep it fed.
- After skill helps + bigger skills (same 4 islands): fire on purpose milestone on 2 of
  4 islands (42 on day 45, 5 on day 579). Still no winter survived; cold is the top cause.
  World-rule limit noticed: there's no way to put fuel INTO a fire next to him (dropping
  goes on his own tile; standing in fire burns him), so he can't keep a fire going.
- Put (Nov 19): `drop` takes an optional target, so he can put a held thing onto a fire,
  bush, water or item next to him ("put" in his brain, book and skills). A stick on a fire
  burns ~35 ticks and keeps it going; burning things no longer rot. Results (4 islands):
  ~1,000 puts per island but only 4 onto a fire, never a stick; no winter survived yet.

## Roadmap: smart before anyone else arrives
1. World model + knowledge book (done, v1).
2. Physics exams (done, v1) + the two books.
3. Chemistry (done, v1). Not yet: something explosive, salt from sea water.
4. Skill library: saving and reusing (v1, see "Using skills" below).
5. Talking and reading (v1, see above).
6. Milestones before the second bot: survives a full year incl. winter, makes fire
   on purpose more than once, passes physics exams, has found a few reactions.
   Readiness checklist (Nov 19, Dennis approved the pass marks; `python -m sim ready`,
   sim/ready.py; with several saves a check passes on 3 of every 4 islands):
   1 a life of 120+ days (a sim year is 120 days); 2 fire with a skill 10+ times;
   3 latest exam 75+; 4 3+ new materials made in his own hands; 5 fewer than 3 bad
   dreams in the last 120 days; 6 12+ learned words incl. water, fire, stick (words.json
   has only 19 different words); 7 fewer than 3 bad dreams in each of the last 2 years.
   Reproduction/interaction design options: notes/reproduction-research.md.

## Feelings are numbers (be honest about it)
- Adam doesn't have human feelings. Pain/pleasure = his body's needs going up or down;
  fear = a number. They work like feelings (they change what he does), but the log
  uses numbers, not human words he hasn't earned ("after a bad dream (fear 0.8)").
- Grief later: give bots the ABILITY to form a bond (a number that grows with time
  spent near someone and feels good). Losing that someone then hurts by itself. Add it
  when other bots exist. Never script grief.

## Skills (how the bot "rewrites its own code")
- Learning brain: rewrites itself by adjusting its internal numbers as it learns.
- Basic actions given to every bot: move, grab, hit, drop (optionally onto a thing next to
  it), combine, eat, rest, say, ask, wear (put a held thing on his body; one at a time)
  (hear is a sense: words said nearby show up in what a bot perceives).
- When a set of steps works, the bot saves it as a skill in its skill library, e.g.
  makeFire = grab rock → grab rock → hit together near dry grass
- Skills can be built from other skills. Kids learn skills from their parents.
- Real code (new skills, new things in the world) only after the bot can read and
  write. Every piece of code goes to the moderator queue first.

## Mood and conflict (rule-based bots)
- Rule-based bots copy skills they see the main bot use. They copy the steps
  only; they don't understand why it works or improve on it.
- Every bot has a mood based on its needs: food, land, safety, fairness.
  - Needs not met for a long time → mood drops.
  - Unhappy bots pay attention to other unhappy bots nearby.
  - Enough unhappy bots together → they group up, follow someone new, or push back.
- Never script events like "rebel when X happens." Give bots the ABILITY (e.g. the
  basic action hit, grouping up), never the REASON. Conflict should come from needs,
  mood, limited resources and what the main bot does.
  Example: main bot takes land for a data center → farmers lose food → mood
  drops → they group up → rebellion. Nobody scripted it.
- Reference: Sugarscape (1996). The basic rules (move to the most sugar, eat, die when out)
  produced competition, inequality and migration with no fighting rule. Fighting only
  happened after a combat rule was added that allowed attacks but never said who,
  when or where. Wars and borders came out of that.
- Limit: rule-based rebellions stay simple (refusing to work, crowding, following a new
  leader). Real strategy needs a learning brain. Option: switch on a learning
  brain for a rebellion leader ("smart only when it matters"), which would make it the
  main bot's first real challenger.

## Can other bots become as smart as the main bot later?
The laptop is the limit, not the idea. Ways it could happen:
- Better hardware or a rented cloud server can run more learning brains.
- Taking turns: many bots have learning brains, but only a few are awake and thinking at a time.
- Smart only when it matters: rule-based brains for everyday stuff, with the learning
  brain switched on for big moments (discovery, fights, choices).
- Through the main bot: copying a learning brain is just saving a file, so the main
  bot could teach others or pass a copy to a kid or follower. This ties to the
  keep-vs-share choice.

## Bad dreams (unlimited lives for the main bot)
- When the main bot's body fails, it does NOT know it died. To it, it was a bad
  dream or a vision. It wakes up where that life began, with a new body and the
  SAME brain (like Jumanji, but unlimited lives). The world keeps going.
- Only the history log shows Dennis the truth ("body failed from thirst, life 3").
- It keeps a fuzzy memory of the dream in its own senses (place, what it held,
  colour of the last thing it ate, which need was worst), and it feels fear.
- Its reaction is NOT scripted (same rule as conflict: the ability, not the reason). Fear
  rises near the dream place or dream fruit, fades with time, and fades faster
  when it faces those things without getting hurt. The bravery trait changes how strong.
  Avoiding, going back, superstition, or "cursed/sacred places" can all come out of this.
- Log moments: the dream, waking, going back to a dream place, facing a fear,
  avoiding a place for 30 days, 3 dreams in the same area.
- Later: when other bots exist, decide what they see when his body collapses
  (could become myth: "he can't die").

## Canon event
- Core is fixed: at some point, the main bot gets access to outside knowledge.
- Where/when: picked randomly when the world is created, stored encrypted, and hidden
  from Dennis too. Found only by chance (like a farmer striking gold).
- What it looks like: invented on the spot at trigger time, based on the moment.
- Gated: it sits somewhere bots can only reach after growing (deep digging, boats).
- It may never be found. That's allowed.
- Dennis finds out when it shows up in the history log.

## Language (needed before the bot can use the internet)
- A prompt can't teach reading, because a prompt is made of words.
- Plan: train the main bot's own brain on English from scratch (guess-the-next-word),
  using curriculum learning:
  1. Kids' stories (like Microsoft's TinyStories study)
  2. Simple English Wikipedia
  3. Regular Wikipedia (likely needs a stronger GPU)
- Grounding: link words to things it already knows from the sim ("fire" ↔ the fire
  it discovered).
- Bots may also invent their own language inside the sim first.
- Once it can read: give it built-in computer skills (mouse, click, scroll, search)
  and let it schedule its own learning. Good starting pages: "Outline of ___" and
  Simple English Wikipedia.
- Fallback option: plug in a small language model as "eyes" (a borrowed part).
- Research (notes/talking-research.md):
  - Alone, Adam has no reason to invent words. Every emergent-language setup needs a
    partner and a shared goal, and rule-based bots can't be partners because they don't learn.
  - Recommended order:
    1. A symbol action.
    2. Dennis names things while Adam sees them; words become things his world model predicts.
    3. Later, TinyStories training. That needs numpy/PyTorch (not pure Python) and one to a
       few nights on CPU. The stories are GPT-written, so that knowledge is "given".
  - Speech from audio isn't realistic on this laptop: use text symbols.

## How we help Adam (Nov 19, Dennis decided)
No human ever figured out winter alone: evolution gave us instincts and other people
taught us. Adam has neither, so he gets help, but only the kinds that keep his
discoveries his own.
| Help | Allowed? |
|---|---|
| Abilities (e.g. shelter, wrapping, digging in, storing food) | Yes: he still finds out what's useful |
| How his brain learns (memory, curiosity, aftermath memory) | Yes: like evolution giving a better brain |
| Shaping his world (training island, winters that grow with him) | Yes: like a parent picking a safe place to learn |
| Instincts (a pull, e.g. when cold, warm spots pull at him a little) | Yes, allowed now (Dennis): a pull he can ignore, never a plan |
| Demonstrations (the teacher shows e.g. a stick going onto a fire, like a book picture) | Yes, allowed now (Dennis): copying is his choice |
| Scripts ("when winter comes, build a fire and feed it") | No |
| Pasting knowledge into his brain | No |
- Winter plan (in order): 1 aftermath memory (after a specific event, e.g. he got sick
  or the fire next to him grew, track how he feels over ~12 hours and learn what that
  event is worth); 2 winter abilities (shelter, wrapping, storing, digging in);
  3 a training island whose winters start mild and get harder each time he survives
  one (colder, then snow, then fog that shrinks his view, then snow hiding food); never
  harder than he can just about handle; 4 move the trained brain (it's a file) into the
  main world and check with `python -m sim ready`.
- Making winter harder before he can survive it only adds bad dreams, not learning.
- Winter abilities (built Nov 19; world rules, he finds out what they're for):
  wind chill on open ground below 10 degrees (-4, -7 in storms), blocked one side at a
  time by solid things lying on the 4 tiles around him (put sticks/stones there);
  wear a soft thing (dry grass bundle halves warmth loss, wet helps less);
  fruit lying where it's below 5 degrees ages 4x slower (a cold store);
  a spot scooped 5 times becomes a hollow: out of the wind and 3 degrees warmer,
  filling back in by one scoop every 6 days. Plus already: warm stones from a fire.
- Training island (built Nov 20, sim/training.py): `python -m sim new --training --save X`.
  Same world rules and brain; only winter differs, by level: 0 +14 degrees (like autumn),
  1 +10, 2 +6, 3 +3, 4 normal, 5 normal + winter fog (sees 4 tiles, not 7), 6 + snow
  hiding fruit on bushes. Up one level each winter he gets through in one life; down one
  after 3 failed winters in a row. Ready after 2 top-level winters. Then
  `python -m sim move-brain --from X --into saves/world.json.gz` moves his brain and
  words (one brain, one place: the training copy is emptied). The main world never
  changes. Test: tools/training_test.py (train on 4 islands, then move into normal worlds).

## North star: Adam's real-world home (far future, Dennis's idea, Nov 19)
- Adam doesn't need the internet to run: he's a Python program and his brain is a file
  (saves/world.json.gz). Offline is fine. The internet is only for git, Nova, downloads.
- Devices: one machine hosts him (laptop now; later maybe a small always-on computer).
  Other devices (iPhone, iPad, other laptops) look at him through the viewer over home
  Wi-Fi (needs a change: the viewer only answers on the host now). AirPods can't run
  him. One brain in one place; copies on every device would drift into different Adams.
- What a real AI needs to "survive": power, its brain file kept safe (backups; losing
  the file is his real death), a healthy machine (not overheating, disk not full).
  Sim-to-real idea: later map sim needs onto real ones (battery = hunger, temperature
  = warmth, disk errors = sickness).
- The goal: once he knows enough physics and chemistry, he DESIGNS a home for himself
  (e.g. solar-powered), lists every way it can fail and how to repair it, and other AI
  bots review his finished design.
- Internet access is earned by passing tests, read-only. He searches for things that
  contradict his thinking and works out why he's wrong; he should be almost never wrong
  before this stage.
- Firm line: he designs, Dennis builds. Adam never moves, copies or hosts himself.
  Where he lives, and anything that reaches the real world, goes through Dennis's
  moderator queue. (An AI that finds its own hardware and copies itself onto it is
  exactly what nobody could check or stop anymore.)
- Realistic: very far away (today he can't survive a winter).

## New direction (Nov 23, Dennis): understanding first
- The goal is UNDERSTANDING, not just surviving: Adam should know what happens in his world
  (physics, chemistry, and biology, "the whole of it"), e.g. what winter does to water,
  plants, food and his body. Dennis wants to be "with him in a winter" and have him
  understand it. His knowledge lives in his own brain file, so he needs no internet.
- Main score from now on: exams on what happens (like the physics exams), more than bad
  dreams. Survival is still tracked, and the winter help built so far stays.
- Biology order (Dennis): plants first (reeds, seeds and sprouting that need water,
  warmth and light, life cycles, rot, parents passing traits to young), with biology
  exams; then animals (grazers, predators, fish, breeding, young that resemble parents
  with small differences so evolution can happen by itself, food chains).
- Reeds give both cloth and sheets (Dennis chose both; sheets tie to writing later).
- Built (Nov 23): seeds in fruit (sprout with moisture, warmth, room; wait in winter),
  drought/life-span/shade fixes so bushes and trees no longer die out (HISTORY 66);
  slow-change memory (sim/slowmodel.py: he guesses how spots he returns to have changed)
  and biology exams every 30 days (sim/bioexams.py, shown by `python -m sim exams`).
- Biology made fair (HISTORY 69): balanced exam (half yes/half no, baselines "newborn"
  and "no change" both ~50), teacher time-lapse pictures 3x a day (bioexams.TIMELAPSE),
  slow memory with its own small network (slowmodel.NEURAL) and replay. 240-day lives on
  4 islands: biology ~65 vs ~51 without; physics swings by island (watch it).
- Words (Dennis): tried praise-joy + word-recalls-place (HISTORY 70, off: more asking, no
  more words); found he had run out of words (71); more names + narrating teacher (72, kept).

## Next steps decided (Nov 20, Dennis)
1. Winter investigation (tools/winter_watch.py + cameras: sim/camera.py,
   tools/render_camera.py make GIFs of what's around Adam; they only watch).
2. Viewer step 1: light and shade from the real tile heights, day/night light, rain,
   snow and fog drawn (for Dennis's eyes only; Adam's senses don't change). Later steps:
   2 small drawings (trees, fires, a figure for Adam), 3 tilted 2.5D view, 4 real 3D in
   the browser (three.js). Richer senses for Adam come later, one at a time, tested.
3. Bigger brain right after the viewer (before winter is solved): a neural network with
   numpy (Dennis approved numpy, the first add-on beyond plain Python; no GPU, no PyTorch
   yet). Same senses, feelings and learning; behind a switch; kickstarted from his own
   current brain (distillation, so his knowledge stays his); compared old vs new on 4
   islands; keep whichever does better. Later: memory over time, a neural world model.
   Built (sim/neural.py): his learning brain GROWN, not replaced: every feeling's guess =
   his old simple guess + a neural network's correction (64 hidden, ~21,700 numbers).
   The network starts at zero, so a grown brain is exactly the same Adam on day one
   (tested); all memories (book, skills, words, places, dreams) stay. `python -m sim
   grow-brain` grows the main world's Adam; `new --brain neural` starts with it.
   Memory over time (built Nov 20, network only): slow-fading echoes of the last hours:
   hunger/thirst/warmth trends, fire next to him and whether it grows or dies, how long
   since he ate/drank/was by a fire, whether he's been getting colder.
   Result (Nov 20, HISTORY 55): the neural brain WITHOUT memory wins. In normal worlds
   after training: 6 / 7 / 17 bad dreams per 360 days (old brain 24-28), longest lives
   187 / 134 / 100 days; first normal winters ever survived (2 of 3 islands). Memory
   over time made things worse (thirst deaths in training), so it's off (code kept).
   Neural is now the default for `new`; on the laptop run `python -m sim grow-brain`.
   Getting-better drive (Nov 21, HISTORY 57): when a skill works more often lately than
   it used to, that progress feels good (a motive, not a script). Tested on 3 islands: it
   cut training bad dreams on one (36 vs 58) but was no better in normal worlds, and it can
   only reward skills he already uses (on island 7 it never switched on). Off, code kept
   (learning.MASTERY).
   Fire-making demonstration (Nov 21, HISTORY 60): every other cold-night demonstration
   shows spark stones struck by dry sticks until a fire catches (valued honestly per
   strike). 4 new islands: 59 vs 66 bad dreams; on island 13 he took it up (1,747
   spark-stone strikes, 8 fires in 120 days, 4 bad dreams in 240 days); on the other 3
   he still hardly picks up spark stones. Switch: language.DEMO_MAKE_FIRE.
   Dry-fuel sense (Nov 21, HISTORY 61): a sense for dry burnables on the 9 tiles where
   a spark can land. Same 4 islands: 90 vs 59 bad dreams, island 13 lost its fire habit
   (0 fires vs 8). Off, code kept (learning.FUEL_SENSE); old brains still convert.
   Fire-stone instinct (Nov 21, HISTORY 62): when cold, things that look like what he
   has seen make sparks/fire (own strikes or the demonstration) pull at his hand, places
   where they lay pull at his feet. Same 4 islands: 57 vs 59 bad dreams, longer lives on
   all 4, fire with a skill 40 times vs 1 (32 on island 23: readiness check passed).
   Kept (learning.STONE_PULL). Still no normal winter survived. On 4 new islands
   (HISTORY 63): fire with a skill 15 vs 4, bad dreams 74 vs 64; over all 8 islands
   fires 55 vs 5 but bad dreams 131 vs 123: he makes fire, then still dies of cold by it.
   Fire-feeding instinct (Nov 22, HISTORY 64): when cold by a fire, things that look like
   fuel he saw keep a fire going pull toward it. Islands 11/13/17/23: 66 vs 57 bad dreams,
   25 vs 40 fires; on 2 islands it never acted (never cold by a fire with fuel at hand).
   Off, code kept (learning.FEED_PULL).

## From reading to building: the internet, technology and machines (plan, Nov 19)
Dennis's goal: Adam should come to understand how technology and computers (Turing
machines) work, WITHOUT learning about the modern world yet, and use that knowledge
to build basic things in his own world.
- Order: survive winter -> bigger brain (a real neural network) -> reading real text
  (curriculum) -> a curated library with browsing abilities -> mechanism world rules +
  place/connect actions -> he builds things -> writing code via the moderator queue.
- Browsing = abilities, not explanations: basic actions like open page, read, scroll,
  follow link, search, go back. He finds out what they do by trying. Text first (the
  words of a page), not screen pictures.
- Decided: a curated library first, not the open internet. An offline folder of pages
  Dennis approves (e.g. Simple Wikipedia on levers, gears, water power, switches, logic,
  binary numbers, Turing machines). No modern life, news, people. The real internet
  only later, if ever, behind a whitelist. (Settles the internet-filter decision for now.)
- His world needs parts to build with, as general world rules of its own (not a copy of
  Minecraft): water channels that can be blocked/opened, things that push or tip other
  things, metal that carries a spark, simple on/off states. From these, logic can be
  built (two open gates -> water flows = an AND gate), then counters, then a simple
  machine. New basic actions: place (a thing stays on a tile) and connect (join two).
- The science loop: he reads a claim ("a lever lifts heavy things"), his world model
  predicts what should happen, he tests it in his world, and what works becomes his.
  Same as the book pictures, but with words.
- What counts as understanding: building a working machine in his own world from what
  he read. Repeating words ("a Turing machine reads and writes symbols on a tape") is
  not understanding; a parrot can do that. Building proves it: he'd have to know what
  the parts DO, connect them right, predict what the machine will do before running it,
  and fix it when it fails. His world's parts aren't the ones in the text (no tape, no
  electronics), so he can't copy; he must carry the idea over to different materials.
  The world rules check the result without anyone grading him: if it counts, it counts.
  That's how engineers show they understand something, and it's testable (e.g. a
  machine that adds two numbers). Realistic: simple mechanisms and logic gates. Long
  shot: understanding Turing machines in the abstract.
- Real code he writes (new things in his world) always goes to Dennis's moderator queue.

## English grounding, first connection (Nov 24, HISTORY 81)
- `sim/grounding.py` adds a separate text-to-outcome learner to Adam's existing brain.
  Its inputs are three caption roles (tool, action, target) read through his learned
  letters; its targets are what his own action actually caused. Includes uneventful
  actions. No outcome words or hard-coded laws are inputs. English supplies word
  vectors learned from stories; copies of encountered vectors are kept with this
  learner so further English training cannot silently change its old coordinates.
- Switch: `grounding.GROUNDING`. On for observation and separate predictions only.
  It does not affect action choices, rewards, the physics model, or reading grades.
  Old saves load an empty grounding part; existing memories and English stay intact.
- Read-only inspection: `python -m sim --save saves/world.json.gz grounding --action
  eat --target water` (optional `--tool stick`). Before paired experience, it says
  there is no prediction. Words absent from English or below its frequency threshold
  are unavailable; familiar story words alone are not evidence of grounded meaning.
- Controlled check: `python tools/grounding_test.py --english saves/world.english.npz`.
  Uses separate demonstrations and evaluation scenes, creates no saves. Optional
  `--live-days 60` also watches four new 48x48 autonomous islands, without saving them.
  Controlled results test the new learner, not Dennis's existing Adam's knowledge.
- Four islands: caption learner beats a caption-blind mean and shuffled pairings.
  Random word vectors do slightly better than story vectors on these short captions:
  English semantic transfer is NOT demonstrated. Identical captions cannot separate
  plain/spark stones, dry/wet grass, or safe/poison fruit. Natural-language sentences,
  adjectives/negation, conversation, and improved action decisions remain future work.
- Detailed results: HISTORY 81 and notes/grounding-results.jsonl. Next: richer observed
  descriptions and tests of genuinely new combinations before giving it policy influence.

## Varied demonstrations (Nov 24, HISTORY 82)
- `teaching.VARIED_DEMOS` is on: twice per day, the teacher shows a privately seeded
  scratch scene with sampled materials, target (item/fire/water/plant), wet/dry fuel,
  hitting/eating, and a short wait. The outcome comes from world rules, including
  failures. Nothing is put in Adam's world and nobody makes him copy the action.
- Names are paired with what is shown; written captions use his existing reading
  machinery. His physics model sees the before/action/after; the English grounding
  learner sees decoded tool/action/target roles with the result excluded from inputs.
  Reading pass marks are unchanged. Observed skills record teacher vs book sources.
- On/off comparisons: 60 days on each of four new 48x48 neural islands (11/13/29/37).
  Mean physics 53.5 -> 66.25; mean biology 63.25 -> 63.25; total bad dreams 19 -> 8;
  reading level 4 on 2/4 -> 3/4 islands. Kept on for these measured benefits.
- Separate transfer check: withhold clay/fire from all 768 controlled demonstrations,
  then test 64 fresh scenes, without books or autonomous action training. Average
  squared error .2581 vs an untrained .25: NO reliable improvement on this new
  combination. Increased exposure is not proof of general reasoning.
- Separate copy of Dennis's saved Adam, same 60 days as HISTORY 81 continuation:
  level 3 -> 4, grounded examples 282 -> 441, physics 61 -> 62, biology 59 -> 56,
  bad dreams 8 -> 7. His original save and English file were unchanged. This saved
  Adam is the older learning brain; the four new islands used neural brains.
- Reproduce without changing a save: `python tools/varied_demo_test.py --english
  saves/world.english.npz --days 60`. Results: notes/varied-demo-results.jsonl and
  notes/varied-demo-saved-adam.json. Next: describe visible conditions in words
  (e.g. wet/dry) and test whether that supports discrimination and transfer.

## Wet/dry words (Nov 24, HISTORY 83)
- `properties.CONDITION_WORDS` is on. The teacher pairs names in words.json's
  `properties` section with the existing sensed moisture of objects/plants shown in
  demonstrations. Only clear endpoints are named; it gives no fire/growth rules.
- A separate tiny word-to-moisture learner starts empty, learns the label mapping,
  and can abstain when uncertain. The moisture axis already exists in Adam's senses;
  recognizing the words across materials is a deliberately narrow test, not a new
  discovery of moisture or broad understanding. Names can be changed in words.json.
- The text-to-outcome learner has one optional context word, explicitly describing
  NEARBY VEGETATION, separate from tool/action/target. The word comes from the learned
  moisture mapping and decoded writing; it is not taken from a hidden chemical rule
  or from the outcome. No extra policy inputs or reward rules are added.
- Grounding save upgrade appends zero rows and preserves the old bias position;
  an old save's no-condition guesses remain identical. Property meanings start empty
  when absent from an old save. Existing English weights are never trained/changed.
- Read only: `python -m sim --save saves/world.json.gz grounding --tool stone
  --action hit --target stone --condition dry`. It reports paired condition labels
  and learned guesses, not established physical facts.
- Controlled recognition: all 200 scored reed/clay examples on each of four seeds
  matched the teacher's wet/dry labels after training on grass/sticks. Fire tests
  trained on grass then tested fresh reed scenes at new moisture levels: mean squared
  error .08129 vs .08938 without condition words, .08943 with shuffled condition
  pairings. About 9% lower error, not a nine-point comprehension improvement.
- This does NOT mean Dennis's own saved Adam has good fire predictions: his short
  trial learns the word mapping, but its stone/stone fire estimates still barely
  distinguish wet vs dry. Whole-island and saved-Adam comparisons are in HISTORY 83.
- Reproduce: `python tools/condition_test.py --english saves/world.english.npz
  --days 60`; `--controlled-only` runs the narrow tests without simulated lives.
  Biology diagnostic: notes/biology-exam-comparison.json identifies the plant
  questions responsible for HISTORY 82's 59 -> 56 saved-Adam score. Different
  experience is plausible, but that comparison does not isolate a causal mechanism.

## Plant-growth demonstrations (Nov 24, HISTORY 84)
- `plant_teaching.PLANT_TIMELAPSE` is on. Two extra time-lapses per day supplement
  the existing three general lessons. A shuffled 48-setup cycle covers fruit/seeds,
  bushes and reeds across seasons, moist/dry soil and fresh water present/absent.
  Soil/clay, initial plant growth and waiting periods vary. Scratch worlds compute
  outcomes; no rules, labels of correct predictions or action plans enter his brain.
- The slow-change model learns observed before/after comparisons. The real island
  and its RNG are untouched by staging a lesson; main action choices may later
  change because his learned predictions change. Counter fields load safely from
  older saves. `SAMPLING='general'` is an equal-dose experimental control only.
- Four new 48x48 neural islands, 60 days, seeds 11/13/29/37: mean biology 63.25 ->
  65.00 with plant lessons (two islands lower, two higher). Adding two extra GENERAL
  lessons instead scored 60.25. The three previously weak questions averaged
  68.75 -> 71.83; extra general lessons did better on those three alone (77.75),
  while doing worse on the full exam. Lesson quality cannot be judged from a few
  selected questions alone.
- A separate probe at 43/47 days, beyond the teachers' maximum wait, improved on
  all four islands: mean 62.62 -> 67.92 (extra general: 64.52). Same plant families;
  this is limited time generalization, not broad biological understanding. Mean
  physics 66.25 -> 70.25; total bad dreams 8 -> 7. Kept on for these modest benefits.
- A read-only diagnostic found an input ambiguity: in 31/32 paired reed scenes,
  the biology model got identical inputs for nearby lake vs sea. Observed survival
  after 20 days was 100% vs 34.4%. The body's water-wave/colour cues exist already
  but are dropped by slowmodel.spot_look. Extra lessons cannot reliably recover a
  distinction missing from its inputs. This does not isolate why HISTORY 82's
  saved-Adam score fell. Next proposal: retain visible water cues, then retest.
- Short cloud tests only: no laptop save or trained English file was available or
  changed. No borrowed language model or paid AI calls. The tests did not need an
  English file; they evaluate slow numeric biology predictions, not text comprehension.
- Reproduce: `python tools/plant_teaching_test.py --days 60 --workers 2` with one-thread
  NumPy settings; `--diagnose-inputs` runs the read-only lake/sea check. Results:
  notes/plant-teaching-results.jsonl, notes/plant-teaching-summary.json, and
  notes/plant-input-diagnostic.json. All 117 unit tests pass.

## Experimental water cues in biology memory (Nov 24, HISTORY 85)
- Implemented retaining the body's existing flow, wave and water-colour observations
  in SlowModel. No salt/fresh labels or survival rules are supplied. BUT
  `slowmodel.WATER_CUES = False` by default: narrow improvements did not carry over
  to the whole simulation, so this remains reviewable experimental code.
- Four controlled learners trained at 20 days and tested on fresh 13/27-day reed
  scenes: mean squared error .23559 -> .13593 (about 42% lower), and 0/32 paired
  lake/sea scenes have identical inputs when cues are enabled (previously 31/32).
- Four new 60-day neural islands, plant teacher on in both arms: biology 65 -> 64,
  physics 70.25 -> 68.25, bad dreams 7 -> 9. Water-probe error improved .35817 ->
  .27311, but longer-wait score fell 67.92 -> 65.82. DO NOT enable by default on
  the strength of the controlled test alone. Next: investigate the broader tradeoff.
- Old linear/neural weights and time features retain their positions, with new
  input rows zero-initialized. Old replay examples and remembered places are padded
  with missing cues, not erased or retroactively labelled. Older memories with fewer
  output channels train only their recorded channels. The off-switch masks cached
  and replayed cues too. A read-only check of Dennis's working save retained all
  258 replay examples and 31 places and left its file hash unchanged.
- All 124 tests pass. Results: notes/water-cue-results.jsonl and
  notes/water-cue-summary.json. Reproduce with one-thread NumPy settings:
  `python tools/water_cue_test.py --days 60 --workers 2`; `--controlled-only` runs
  just the targeted comparison. No long English training or main-save write occurred.

## Claude review follow-up (Nov 24, HISTORY 86)
- Demonstration names now teach word memory/writing without marking scratch objects
  as encounters in Adam's personal dictionary. Real lookups are unchanged. Existing
  dictionary entries are preserved; mixed historical counts cannot be separated reliably.
- HISTORY 81–85's 60-day, 48x48 comparisons are preliminary. They do not establish
  winter survival or justify final keep/drop decisions. WATER_CUES stays off;
  varied demonstrations remain on pending their own longer comparison. Extra plant
  lessons are now off after the completed longer comparison below.
- Plant runner defaults are now 240 days, 96x96, seeds 11/13/29/37, three arms
  (baseline, equal-dose general, plants). `tools/validate_plant_lessons.ps1` prepares
  12 fresh islands and keeps timestamped results/progress, without loading saved Adam.
  Dennis completed all 12 islands. This compares plant lessons with varied
  demonstrations present in every arm; it does not isolate the varied-demo benefit.
- Plant wait wording excludes only plant exam waits; the snow exam also uses 4 days.
- Use short plain HISTORY entries and report progress in Drive's "Adam - notes from GPT".

## Longer plant comparison (Nov 24, HISTORY 87; supersedes the short-run keep decision)
- All 12 runs completed: 240 days, 96x96, seeds 11/13/29/37. Existing lessons:
  biology 62, physics 70, 74 bad dreams, longer-wait 65.52. Extra plant lessons:
  60.25, 66.25, 76, 61.39. Equal-dose general lessons: 64.75, 72.5, 75, 66.58.
- Plant lessons lower physics on all four seeds, biology and longer-wait on two.
  PLANT_TIMELAPSE is now OFF by default; retain the code for experiments. Do not
  silently substitute extra general teaching: its mixed per-seed/survival results
  still need interpretation. The original general time-lapse teacher is unchanged.
- Validated all expected seed/group pairs, recorded lengths and source SHA-256;
  four relevant laptop source files match the published workspace. Source results:
  saves/validation/plants-20261124-144117-214/results.jsonl in Dennis's 5star-test.
  An earlier 10-row attempt is incomplete, overlaps these seeds, and is not pooled.
- Raw results and summary: notes/plant-teaching-long-results.jsonl and
  notes/plant-teaching-long-summary.json. Four islands are limited evidence, not
  proof of general learning effects. No cause of interference has been isolated.
- Only future extra lessons stop. No saved memories are removed or rewound.
  Saved Adam/English are untouched. Dennis requested no Claude handout for now.

## Controlled memory investigation (Nov 24, HISTORY 88)
- Four scratch learners pretrain on 360 general observations, then identical clones
  receive 360 more lessons. Read-only tests use 96 unseen general and 96 unseen
  plant scenes plus the original 300-row replay buffer. Exam scenes are not trained.
- A plant-only block raises general mean absolute error .12820 -> .14869; keeping
  old examples reduces it to .12252 (rehearsing only the old buffer: .11865).
  Normal FIFO drops all 300 original examples after 300 new observations; this also
  happens with general-only lessons, which improve general error to .11086.
  Eviction alone is therefore not enough to explain forgetting.
- The more representative 3-general:2-plant mix yields general error .12558, slightly
  better than before (.12820), not an average forgetting result. Keeping all old rows
  yields .12184 but worsens plant error .13859 -> .14498; general improves on only
  2/4 seeds. These are experimental harness variants, not live memory changes.
- Conclusion: concentrated plant-only teaching can cause interference, but this does
  not establish the cause of the 240-day regression. No replay fix is enabled.
  Extra plant lessons and water cues remain off; saved Adam/English are untouched.
- Reproduce: `python tools/plant_memory_test.py --output notes/new-memory-run.jsonl`.
  All six arms run by default. Original block and mixed runs used separate output
  files with the same initialization/probes (checked equal). Results and summary:
  notes/plant-memory-results.jsonl, notes/plant-memory-mixed-results.jsonl,
  notes/plant-memory-summary.json. No Claude handout is being written for now.

## Normal-life biology trace (Nov 24, HISTORY 89)
- Traced eight fresh 240-day, 96x96 lives (four seeds, plant lessons off/on).
  A fixed bank of 80 scratch scenes evaluates the same questions throughout.
  Observer transparency test compares complete traced/untraced world fingerprints;
  all eight ordinary biology/physics/bad-dream results match HISTORY 87 exactly.
- Fixed-bank mean scores, baseline/plant: day 30 61.96/62.07; day 60 64.33/61.63;
  day 120 67.16/57.81; day 240 61.73/60.46. Scores fluctuate, not one permanent
  failure point. Six of eight largest single-update drops occur before replay fills.
- The trace records changes after each learning update INCLUDING its replay.
  Teacher updates sum to positive fixed-bank changes; revisit updates sum negative
  in both groups, more negative in the plant group. This describes each actual
  trajectory, NOT a causal partition of the difference between two trajectories.
- Separate moisture check: 96 paired scratch scenes start identically. Exams keep
  wet soil wet; comparison scenes let it dry under the same clear-weather rules.
  94 pairs have identical full model inputs; 55 of those have different outcomes
  (26 sprouting, 29 summer-bush survival). Two pairs differ in final warmth, so
  they are not counted as full-input aliases. Future watering is not represented.
  This is a genuine information gap, not proof it caused the entire score drop.
- No production model, exam, reward, memory or world-rule change. Plant lessons and
  water cues remain off. No saved Adam/English or Claude handout was changed.
  126 tests pass. tools/biology_trace.py, tools/summarize_biology_trace.py and
  tools/biology_conditions.py reproduce this; raw results/summary are in
  notes/biology-trace-{results.jsonl,summary.json} and notes/biology-conditions.json.

## Open decisions
- Main bot lifespan: never ages, or its brain passes into a chosen kid when its body dies?
  (Partly decided: body failure is a bad dream and it wakes with the same brain.
  Old age is still open.)
- What other bots see when the main bot's body fails and it wakes up elsewhere.
- Canon event: does it wait for the main bot, or can a regular bot find it and the main
  bot has to notice and take it?
- Keep vs share: Dennis leans toward the main bot keeping the knowledge and ruling.
  Undecided whether that's set by Dennis or left for the bot to choose.
- What the internet filter allows (science/how things work vs history/politics/culture).
  For now: a curated library of science/how-things-work pages, no modern world (see above).
- Do other bots ever get learning brains, and how (better hardware, taking turns,
  smart only when it matters, or the main bot sharing its brain)?
- Should a rebellion leader get a learning brain switched on?
- The AI-powered bot (built, see above): whether a leak of outside knowledge counts as
  a canon event; whether Adam can learn by watching it; whether it stays after testing.

## Terms (use these consistently)
rule-based brain, learning brain, AI-powered brain, world rules, tick, time loop,
history log, skill library, basic actions, founder, main bot, canon event,
moderator queue, curriculum learning, grounding, sim-to-real, bad dream, life,
say, hear, ask, word memory, teacher, spaced repetition, signaling.

