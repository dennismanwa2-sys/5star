# AI Civilization Sim — Conversation History (Nov 15–16, 2026)
Each entry: what Dennis asked → what was answered and why.

1. Dennis asked about a "Vision Quest" movie with AI bots running a real-world-like
   world (police, workers, people choosing where they start).
   → Couldn't identify that movie (Vision Quest 1985 is a wrestling film; Marvel's
   VisionQuest is about Vision). The idea itself is real: Stanford Smallville (25
   ChatGPT bots threw a party), Project Sid (about 1,000 bots in Minecraft with jobs, taxes and
   religion), Harvard's 8-billion-bot sim (bots don't fully act like humans). Called
   a multi-agent simulation.

2. Start small: a stone age family that reproduces and evolves to a city, so bots
   act like real humans.
   → Possible, but AI models already know the modern world, so they'd act out
   knowledge instead of discovering it. Humans act from hunger, fear and death, so
   bots need survival needs, locked knowledge, reproduction with mixed traits, and
   self-organized roles. Cost problem: each AI decision is a paid call.

3. Is it running here, or does it need an API key?
   → Nothing was running. Rule-based = free, no key. AI-powered = API key, paid.
   Local AI model = free, but needs a good GPU.

4. What is hardware, and can we build it?
   → Hardware = physical parts (CPU, RAM, storage, GPU). Rule-based runs on any PC;
   local AI needs GPU memory (VRAM).

5. Build the hardware ourselves with Claude as designer?
   → Yes, as a PC built from parts (Claude picks, Dennis assembles). Custom chips are
   not realistic. Asked for a budget.

6. Dennis doesn't have that; has a Zenbook. Could it run on Roblox servers instead?
   → The Zenbook handles rule-based fine but is weak for local AI. Roblox works (map in
   Studio, NPC bots, evolution, discovery, HttpService for AI later), but servers close
   when empty (DataStore + fast-forward), there's a limit of a few hundred NPCs, and time
   would need speeding up.

7. A keep-alive bot opening Roblox (like the Canvas bot), a movie-watching bot later,
   and the bot writing its own code as it discovers (e.g. fire), with Dennis moderating.
   → NVIDIA Voyager wrote its own skill code into a skill library. Split into world
   rules (hidden physics, no "fire button") and bot-written skill code, with a
   moderator queue. Keep-alive problems: 20-minute idle kick, possible Roblox rule
   issues, laptop stays on anyway. Netflix blocks screen capture. Suggested
   Minecraft plus a cloud server.

8. Run overnight with a daytime "bedtime"; Minecraft is blocks, not the real world.
   → The night schedule works. A bot only knows its own world. Any game tree is fake.
   Bots read data, not pictures, so what matters is realistic rules, not graphics.
   Suggested running it as a laptop program instead of Roblox.

9. Bring it to real life later (a camera); evolve to investing, governments,
   airplanes; kids copy what it learned; "only Adam."
   → Sim-to-real: ideas carry over, objects don't (a vision AI could recognize objects).
   Tribes, leaders and laws are realistic; airplanes from real discovery have never been done.
   Kids: full copy vs teaching (teaching gives variety). A single founder works,
   with kids as copies with small random changes.

10. What has actually been done? Could it reach education and an Einstein?
    → OpenAI hide-and-seek (tool use discovered), AlphaZero (new chess strategies),
    Smallville, Project Sid. Education is realistic. A smart outlier is realistic.
    Real chemistry needs simulated atoms (supercomputer). Humans took about 300,000 years.

11. A "canon event": once smart, one bot gets the internet, keeps it (leads) or shares
    it; the world becomes its own different world (Marvel-style freedom).
    → Buildable: learning brains before, the event, the bot's choice. Keep it different
    by filtering to science only and making the world rules differ from Earth.

12. Don't design the event; it should happen at random, like striking gold or oil.
    → Only the core is fixed. Where/when are random and encrypted (hidden from
    Dennis too), what it looks like is invented at trigger time, it's gated behind
    growth, it may never happen, and it's revealed in the history log.

13. How does running it as its own laptop program work?
    → Python: world, bots, time loop/ticks, saving, viewer, and the night schedule with
    Task Scheduler.

14. What does the environment start with?
    → Ground, water, air/weather (lightning starts fires), sun, plants, animals, the
    founder knowing nothing, and the hidden canon event. Layout randomly generated.

15. Is a better GPU needed?
    → No. The Zenbook is enough for the world plus rule-based brains plus a 2D view. A GPU
    is only needed for local AI-powered brains or realistic 3D. Keep the laptop on a hard surface overnight.

16. Are bots after Adam AI or code? Parent and kids should be the same type.
    → Everyone is code; only the brain differs. Three brains: rule-based (can't
    discover), learning (discovers, free, its own), AI-powered (smart, already
    knows our world, paid). Chose learning brains for the whole family line.
    (Later replaced by entry 21: only the main bot has a learning brain.)

17. How does it rewrite its own code with a learning brain?
    → The learning brain rewrites its internal numbers. Skills are saved sequences of
    basic actions (makeFire example) = its own code in a tiny action language.
    Real code comes after the canon event, through the moderator queue.

18. Limits of AI-powered brains; Dennis wants "just a bot," with its own code making it what it is.
    → An AI-powered brain is rented, frozen, already knows our world, and costs money. A learning
    brain is its own, free and inheritable, but less smart. The real line is borrowed brain
    vs its own brain. A learning brain can't read the internet.

19. Why can't it use the internet on the computer like the Canvas bot? Use a separate
    Windows user, no access to Dennis's files, maybe its own email.
    → Access is easy; understanding is the hard part (the Canvas bot summary uses an
    AI-powered brain that already knows English). A separate standard user is a good
    idea; never an admin; a VM gives stronger walls. Email: Dennis creates it.
    Online actions come from Dennis's Wi-Fi.

20. Sim time is fast, so doesn't it have time to learn to read?
    → The sim slows as it grows, the internet runs at real-world speed, and brain size matters
    more than time (an insect-sized brain won't learn to read). Realistic: bots invent
    their own language in the sim.

21. Then only the main bot gets a smart brain; it keeps the knowledge and rules
    (like the Loki timekeeper ruler).
    → Main bot = the only learning brain; others are rule-based. Open: lifespan, who
    triggers the event, keep vs share. Trade-off: no surprise Einstein; more one ruler's
    story than a civilization's.

22. Like a baby learning a phone: give it a starter kit for using the internet and a learning schedule.
    → Built-in computer skills: yes. Curriculum learning: yes. "Outline of ___"
    pages and Simple English Wikipedia are good starting points. A prompt can't teach reading.
    Option: a small language model as "eyes."

23. How can it learn English first? Give it a whole encyclopedia?
    → Guess-the-next-word training. Curriculum: kids' stories (TinyStories) →
    Simple English Wikipedia → Wikipedia. Then it's the bot's own brain, not
    borrowed. Takes days to weeks overnight; full Wikipedia needs a stronger GPU.
    Grounding links words to sim things.

24. Did those past projects start from scratch?
    → From scratch: hide-and-seek, AlphaZero (huge compute). Already knew everything:
    Smallville, Project Sid, Voyager. This project combines both approaches.

25. Is this Claude Code? How to transfer it?
    → It's regular Claude chat. Handoffs don't reliably carry context. Fix: CLAUDE.md
    + HISTORY.md, the same idea as Dennis's COORD.md/NOTES.md system (files carry
    over, chat doesn't).

26. Why hasn't Anthropic done this?
    → Partly has ("Keep going in Claude Code" button, Teleport between Code
    sessions), but chat → Code isn't finished. Likely reasons: Code is tied to a
    repo/folder, chats are messy, and long chats use up room.

27. Will the other bots ever be as smart as the main bot?
    → Yes, the laptop is the limit, not the idea: better hardware/cloud, taking
    turns, smart only when it matters, or the main bot passing a copy of its
    brain (ties to keep vs share). Whether others get smart could become the
    world's decision.

28. After the canon event, can rule-based bots learn the master's skills? If the master
    takes land for a data center, will they rebel?
    → They copy skills (steps only, no understanding). Rebellion only through general
    rules, never scripted: mood from needs → unhappy bots find each other → group up /
    follow someone new / push back. Sugarscape (1996) mentioned as a real example.
    Limit: simple rebellions only; a rebellion leader could get a learning brain.

29. How did Sugarscape get conflict if the rules had no conflict in them?
    → Correction: the basic rules (move to sugar, eat, die) only produced
    competition, inequality and migration, not fighting. Fighting needed an added
    combat rule that allowed attacks but never said who/when/where. Lesson: the
    action has to exist, the reason doesn't. In this sim, "hit" is already a
    basic action, so conflict can come from needs, mood and limited resources.

## Claude Code sessions
30. (Nov 16) Chat moved to Claude Code. Notes saved as CLAUDE.md + HISTORY.md in the
    new private repo `5star`. Built version 0.1: world rules (terrain, water, weather,
    lightning, plants, fruit/poison/rot, sparks/fire/burning sticks, chipping stones),
    Adam with needs and basic actions, history log, save/resume, bedtime (--until),
    and a Chrome viewer. Adam has a placeholder random brain (dies of thirst within
    days), which is the baseline for the learning brain. Next: the learning brain.

31. Who is dying?
    → Only Adam (the only bot). His placeholder random brain doesn't connect drinking
    with feeling better, so he dies of thirst in 3–4 days. Options for what happens
    when he dies: fresh Adam with the same brain, fresh Adam with a fresh brain,
    or practice worlds.
    Dennis chose: fresh Adam, same brain, unlimited lives ("like Jumanji").

32. Let him not know he died: he wakes like from a bad dream or a vision, and chooses to be
    scared or face his fear. What else can happen?
    → Built it without scripting the reaction: a fuzzy dream memory + a fear feeling;
    his brain and bravery decide. Possible outcomes: avoiding, going back, learning,
    superstition, cursed/sacred places, later a prophet figure.
    Dennis chose: he wakes where that life began; the log shows key fear moments.

33. "Shaken"? Does Adam have feelings, grief, pain from fire?
    → No human feelings. "Shaken" was narration. Fire does hurt his health; his
    brain gets a better/worse score per tick (closest thing to pain/pleasure); fear is a number.
    No grief (nothing to lose yet). With learning, these work like feelings.
    Dennis chose: honest log wording (numbers), and plan a "bond" ability for later grief.

34. Start the learning brain.
    → Built reinforcement learning with one head per feeling (hunger, thirst, warmth,
    energy, health, calm, curiosity), place memory, curiosity, eligibility traces.
    Problems found and fixed along the way: water too far for a 4-tile view (more water,
    7-tile view), resting/hitting loops, guesses inflating (switched to on-policy updates),
    and combined items with huge length swamping the brain (senses now saturate).
    Result: half as many bad dreams as random, lives up to ~95 days. He survives
    spring/summer; winter cold kills him. Fire/warmth is the next wall.

35. Don't add rivers and lakes; let them form naturally from rain, with the river
    mouth somewhere random.
    → Replaced hand-placed rivers/lakes with a water process (sim/water.py): rain falls
    (more on high ground), runs downhill to the sea, fills dips into lakes when enough
    water flows in, and carves rivers where enough water gathers. Streams join; the
    mouth is wherever the land leads. Added as a core principle: nothing hand-placed.
    Adam still learns on these worlds (lives up to 90–95 days).

36. Dennis wants Adam to understand basic physics from his environment, unrestricted,
    then chemistry built on it; test by adding new things and seeing if he recalls;
    no limits on experiments ("dark engineering"); learn from mistakes. Adam must be
    smart (physics + chemistry) before a second bot is added.
    → Plan: (1) world model + knowledge book, (2) physics exams in a copy of the world,
    (3) chemistry from hidden elements, (4) skill library, then milestones before bot #2.
    Q: is Adam guessing on his own? → Claude builds the habit of guessing; every guess
    comes from his own experience. No world rule is visible to him.

37. Built phase 1 (world model). Lab check: the guessing brain can learn spark physics and
    generalise to new stones. In the world he rarely held two stones (no food/water at
    the rocks), so rivers now carry pebbles down from rocky land (a natural process).
    Added salience (surprises stick) and replay (more while resting).
    Results: object permanence, rot → sickness, knapping, his first sparks/fires on some
    worlds. Plain-stone sparks not yet generalised. Research on reproduction in other
    sims saved in notes/reproduction-research.md.

38. How can Adam learn to talk? Don't bots talk in ones and zeros?
    → Everything is stored as 0/1, but storing isn't talking. Talking = symbols both sides
    learned to link to meaning. Bots that invent languages do produce code-like signals
    humans must decode. Research (notes/talking-research.md): alone he won't invent words
    (needs a partner + shared goal); Dennis can teach words cheaply (cross-situational
    learning); TinyStories needs numpy/PyTorch and nights of CPU; speech isn't realistic
    on the laptop. Recommended staged hybrid: symbol action → Dennis names things →
    later TinyStories, seeded with his grounded words.

39. Start phase 2 (physics exams). Find 2 books he can understand to get interested in
    physics/chemistry; put them where he goes, never force him, move them if he misses
    them. Are the memories stored? Could an AI bot be added to compete/learn from, and
    could Adam persuade it to share outside info?
    → Built exams (10 experiments with never-seen things, in a scratch world, every 30
    days). Chose Faraday's Christmas lectures for young people (public domain): "The
    Chemical History of a Candle" and "On the Various Forces of Nature". Adam can't read,
    so books show pictures (experiments by this world's rules) while held; text kept
    for later. Gutenberg was down for maintenance; `python -m sim fetch-books` gets the
    text. Results: he picked up both books on all 3 worlds; exam scores 51–71 vs ~40
    newborn. Memories: yes, everything is in the save file and survives bad dreams.
    AI bot: possible (explained), added to open decisions.

40. Start chemistry; build the AI bot too, to use Claude API credits (available until Nov 25).
    → Chemistry: this world's own 7 hidden elements (flare, ember, mist, grit, rust, metal,
    brine), temperature on every thing, general heat rules → charcoal, ash, pottery,
    metal, cooked (safe) fruit, warm stones. Adam can scoop clay/sand/soil and feel heat.
    Tests prove each reaction is reachable. In 3 worlds × 625 days he made his own fires on
    2 worlds, which produced the first ash and cooked grass; no pottery or metal yet.
    Exam scores 64–75 vs ~50 newborn. Fixed a false "discovery" (combining counted as
    a change) that made him combine until exhausted. Note: world layouts changed (ore
    stones), so "world 42" is now a harder island (sea next to his wake spot).
    AI bot: sim/aibot.py, `add-ai`, call budget per run, logs all plans and speech, told
    to stay inside the world. Default model claude-opus-5-5 (SIM_AI_MODEL to change).
    Couldn't test live from the cloud session: Anthropic keys can't be stored as network
    secrets there. Offline tests pass (no key → habits). Run it on the laptop with a key.

41. New feature: talking and reading. Basic actions say/ask, hear as input; word memory
    (one hearing saves a word; tracks correct uses and last use); the teacher only answers
    ask, stops after a few correct uses, spaced repetition reminds once; words must be
    useful (signaling; rule-based listeners); books go pictures -> one word -> letters ->
    sentences -> real books. Adam's brain stays his own.
    → Built sim/language.py, words.json (Dennis's words), say/ask actions, sounds, word
    memory in the learning brain, teacher, skill library, reading levels, rule-based
    listener (sim/rulebrain.py, not added to the world by default), `words` and
    `add-listener` commands, viewer section, tests. Added a "yes" from the teacher after
    correct uses (switchable) because alone, words otherwise get him nothing.
    Results: ~10 words learned per world, teacher reminders working, first words read by
    sight (day 24), reading level 2 on one world. Fixed two false discoveries (combining
    counted as sharpening/changing) and colour-split duplicate skills.
    Dennis asked where the project is: it's only on GitHub (branch
    claude/zealous-cannon-hblnf3), nothing on his laptop yet; explained clone + setx
    ANTHROPIC_API_KEY on Windows.

42. Should Dennis add the rule-based listener now? → Not in the main world yet; test first.
    Dennis's own comparison on his laptop (island seed 5, 20,000 ticks ≈ 208 days, his
    first runs; still on code from before the last fix, so the false "combine → sharper"
    skill shows up in both):

    |                         | With Eve (listener) | Adam alone |
    |-------------------------|---------------------|------------|
    | Bad dreams              | 37 (life 38)        | 10 (life 11) |
    | Words learned           | 8                   | 8          |
    | Heard "sea" / "water"   | 26 / 19             | 3 / 3      |
    | Reading                 | level 2, 8 letters, 2 words read | level 2, 10 letters, 3 words read |

    Eve spread words (Adam heard them 6-8x more), but he didn't learn more, and his body
    failed almost 4x as often. Decision: keep the main world Adam-only; make the listener
    useful to him before trying again. Also seen: forgetting works (unused "clay"/"sand"
    faded to 0.00), and "grass"/"dirt" stretched to two kinds of things each.

43. Add the comparison, then work on the listener.
    → Correction to entry 42: one island isn't enough. Rerun here on 8 islands (20,000
    ticks each), Adam alone vs with Eve: 152 vs 138 bad dreams in total; Eve made things
    better on 5 islands, worse on 2 (seed 5, Dennis's island, was the worst case: 17 vs 48),
    same on 1. Adding Eve only shifts the world's dice; that alone changed nothing.
    Adam's first days shape his brain, so single comparisons can mislead.
    Real problem: Eve died of thirst in ~10 days. Improved her rules: walk toward water
    and food she sees; drink any fresh water and avoid water that looks like what made
    her sick; remember where she drank; search in a straight line; rest when exhausted;
    follow whoever is around; carry fruit when not hungry; share it when a nearby
    creature names it; ask the teacher; warn (say the word) near things that hurt her.
    Result: Eve lives 13-53 days on 7 of 8 islands (was 4-40), mostly dying of hunger now.
    Adam with her: 140 bad dreams vs 152 alone, similar word counts. Sharing hasn't
    happened yet (she rarely holds fruit at the moment Adam names it).

44. Go ahead: skill reuse (roadmap item 4), aimed at the winter milestone.
    → Skills keep a repeatable recipe; "use a skill" became one of his choices; he runs
    its steps, skipping done ones, and senses each skill's track record. First version had
    useless skills used hundreds of times (recipes ignored colour, so plain stones were
    used instead of spark stones; junk steps like "eat" got saved). Fixed: colour-aware
    matching and recipes = key step + the grabs that fetched its things.
    Results: world 42 made fire on purpose 11 times (milestone reached day 231); best flash
    skills work ~half the time. Two of four islands never discovered sparks. Winter still
    not survived: next wall is staying by a fire and keeping it fed.

45. Do 1 (link cold to making fire) then 2 (bigger skills from smaller ones).
    → 1: place memory never recorded warm spots (warmth rises slowly, the threshold was
    too high); fixed per need. Skills now remember what they did for each feeling over the
    next 24 ticks, and "helped with what I feel now" is a sense when choosing.
    2: a step right after a skill that uses its fire or what's in hand and makes a feeling
    better is saved with it as a bigger skill. First version glued unrelated steps
    (spark then drink water) into long nested chains and slowed the sim; restricted to
    related steps and one level.
    Results: fire-on-purpose milestone on 2 of 4 islands; winter still not survived.
    Found a world-rule gap: he can't put fuel into a fire next to him, so fires can't be
    kept going.


46. Dennis said yes: `drop` can take a target. Adam can put what he holds onto a thing
    next to him (fire, bush, water, an item); in his own mind this is "put". New brain
    block and world-model action ("put stick onto fire" in his book), usable in skills.
    Plain drop still lands underfoot. The AI bot can do it too ("drop 0 3").
    World rules decide the rest: a dry stick on a fire burns ~35 ticks and keeps it going
    (fed every 30 ticks, a fire burned 1,500+ ticks; unfed it dies in ~15).
    Bug found: the "fallen sticks rot" rule also removed sticks while they were burning.
    Fixed: burning or hot things don't rot.
    Results (4 islands x 625 days): he tries "put" ~1,000 times per island, but put
    something onto a fire only 4 times (stones, island 42), never a stick. Fires are rare
    and short, and he's almost never holding a stick next to one. Fire-on-purpose
    milestone again on island 42 (day 135). Still no winter survived (longest 94-97 days;
    cold is the main cause on all 4).
    Also answered: the books are Faraday's "Chemical History of a Candle" and "Various
    Forces of Nature". Gutenberg isn't the only source (Internet Archive, Wikisource,
    mirrors); this cloud session can only reach gutenberg.org, Dennis's laptop can reach all.

47. The book texts. Gutenberg stayed down, so Dennis put his own copies in Google Drive.
    Candle: a 200-page PDF of the Hammack & DeCoste 2016 edition (5 lectures, lightly
    modernised, plus modern lecture guides and teaching material). Kept only Faraday's
    lectures (~14,400 words); the guides were left out because they explain things with
    modern chemistry (molecules) the book shouldn't hand Adam.
    Forces: 240 page photos of the 1894 Chatto & Windus edition. Too big for the Drive
    download (11.4 MB > 10 MB), so Dennis split it in two on his laptop (pypdf).
    Installed Tesseract OCR (Dennis: "in case we need it later"), read every page,
    assembled paragraphs from word positions, fixed ~100 misread italic words and the
    drop-capital lecture openings, checked pages against the photos. Six lectures +
    the lighthouse lecture, ~33,600 words. Preface, notes, catalogue left out.
    Bug found while cleaning: removing a page header also deleted the paragraph after
    it; fixed before saving.

48. Test world for fire (tools/fire_test.py, test only): 30 dry sticks kept near where
    his life began + a lightning fire there about every 2 days. 4 islands x 625 days,
    normal vs fire-rich. He spent up to 4x more hours by fires (once 64 h straight) but
    fed sticks to a fire 0-2 times and never got through winter.
    Found why: a fire next to him only added ~6 degrees, so on a winter night (-8) it was
    still -2 beside the fire: no warmth at all. Dennis approved: fires now add ~+25 next
    to one, ~+12-17 two steps away (FIRE_HEAT). Also a bug: a lightning fire right after
    a step got saved as a skill "a fire starts <- move"; walking/resting/talking can't be
    skill steps now.
    Rerun with warm fires: still no winter survived (longest 93-97 days), sticks onto a
    fire 0-1 per island, longest stay by a fire 7-17 h. So the world now makes it
    possible; his brain doesn't find it. Fire-rich islands also had more sickness deaths
    (not yet explained).
    Also built `python -m sim ready` (Dennis's 7-check readiness list; a sim year is 120
    days, words.json has 19 words so the word mark is 12+). Now: 0 of 7.

49. Sickness check: the "sickness" bad dreams are mostly sea water. On a fire-rich island
    he drank salt water ~330 times in 300 days: a sip helps thirst a little at once, the
    sickness hurts slowly over 20 ticks, so his brain barely links them. Same root
    problem as fire: consequences that come later.
    Option 1 tried: warmth and health feelings look ~a day ahead (gamma 0.99, lambda 0.97,
    rewards scaled to keep guesses the same size). Result (4 islands x 625 days): worse.
    More bad dreams on most islands (normal world 47-88 vs 43-49 before), more sickness,
    no sticks put on fires, no winter survived. Reverted.

50. Tried Adam's own guesses (sick, fire, each need) as extra senses when choosing:
    alone, a bit worse; together with the water fix, mixed (2 islands better, 2 worse)
    and the sim 2-3x slower. Switched off (EXPECT_SENSE = False), code kept.
    Found the water look-alike bug (the research agent found it too): at drinking time,
    sea and lake water felt identical to him (only "flowing or still"), and the exam
    asked him to tell them apart. Water in reach now shows its colour and waves.
    But he STILL drinks sea water (~350 times in 400 days on island 5), and 226 of 253
    times he wasn't even thirsty, with no fresh water in reach. The bait: a sip of sea
    water still quenches thirst a little (+0.05) right away; the sickness comes later.
    Research note added: notes/research-adam-stages.md (prior work; failure modes,
    tests and ideas per stage). It also spotted that rotten fruit looks exactly like
    fresh fruit (age is hidden and nothing visible changes).

51. Winter help built (Dennis allowed instincts + demonstrations): aftermath memory
    (after sick/fire/flash/glow/fire-grew, learn what the event is worth to each need
    over ~12 h; felt at once next time), instinct (urgent need: places that helped pull
    a little; cold: fires within 3 tiles; thirst: any water he sees, and drinking),
    teacher demonstration (while cold, every ~12 h: a stick put on a dying fire on a
    winter night keeps one ~0.28 warmer over 10 h; only his warmth feeling watches),
    a fed fire looks bigger. World fixes: sea water makes him thirstier (salt drinks
    253 -> 29 per 200 days), old fruit browns.
    First result: he feeds fires! Sticks onto a fire on fire-rich islands 7: 41, 2: 23
    (was 0-1). Island 5, 150 days: 38 bad dreams with none of the help, 11 with it.
    Winter abilities built: wind chill + shelter (solid things on the 4 sides block it),
    wear (dry soft thing halves warmth loss), cold store (fruit below 5 deg ages 4x
    slower), hollows (a spot scooped 5x: out of the wind, +3 deg).
    Problems found on the way: (1) after the sea fix he went off ALL water (exploration
    collapse: still water looked alike, he stopped drinking and never relearned lakes).
    Fix: lakes calm (waves 0), and a drinking instinct (thirsty: water pulls). (2) A
    "what I'm wearing" sense added to every choice confused his learning: island 2,
    120 days: 26 bad dreams (17 thirst, he wore soil lumps) vs 9 without it (0 thirst,
    he wore dry grass bundles by himself). Removed.

52. Full test after the fixes (winter help + abilities, drinking instinct, no worn
    sense), 4 islands x 625 days. Normal world: 46 / 52 / 38 / 42 bad dreams (before all
    the winter work: 49 / 43 / 47 / 49; the broken run before the fixes: 81 / 45 / 73 /
    104). Thirst and sickness nearly gone (0-9 per island); cold is now almost the only
    cause (34-40). Longest life 93-98 days: still no winter survived. Fire-rich island 2:
    28 sticks onto a fire, 89 hours by fires. Next: the training island (winters that
    start mild and grow with him).

53. Training island (sim/training.py; Dennis approved): winters start mild and grow with
    him. Test: 4 islands x 1,500 days of training, then each brain moved into a normal
    world for 480 days (tools/training_test.py).
    FIRST WINTERS SURVIVED: on the training islands his longest lives were 243-369 days
    (up to 3 sim years), with 2-6 lives of a year or more per island. Fewest bad dreams
    yet (18-51 in 1,500 days).
    But he climbs only to level 2-3 (winters +6 / +3 degrees) and slides back; never
    reached normal winters (level 4) or graduated. In the normal world afterwards: no
    winter survived (longest 92-96 days), cold still the main cause. The skills that
    get him through mild winters don't carry over to real ones yet.

54. Cameras built (sim/camera.py records the 17x17 tiles around Adam every few ticks;
    tools/render_camera.py makes GIFs; they only watch). Winter investigation
    (tools/winter_watch.py), 4 training islands x 720 days, 24 winters:
    He gets through winters ONLY by wearing a soft bundle (94-100% of the winter in the
    ones he survived) and resting. In 24 winters: 0% of the time next to a fire, 0
    things put on a fire, never a warm stone; hollows and shelter only now and then
    (island 42 once: 71% in a hollow, 3.3 sides sheltered, survived).
    Failed winters: wearing drops (33-87%: after a bad dream his things stay where his
    body fell and he must find a new bundle) and wearing alone isn't enough below +6.
    So fire, the strongest tool, is never used in winter. Fire-making needs spark stones
    and dry tinder, and in winter grass is wet and he doesn't carry stones.

55. Old vs bigger brain (tools/training_test.py, 1,000 days training island, then 360
    days in a normal world). Two runs hit the 2-hour limit, so not every island finished.
    Normal world bad dreams / longest life / lives of a year+:
      old brain:            island 5: 28 / 79 d / 0, 7: 26 / 93 d / 0, 42: 27 / 92 d / 0,
                            2: 24 / 97 d / 0
      neural, no memory:    island 5: 7 / 134 d / 1, 7: 17 / 100 d / 0, 42: 6 / 187 d / 2
      neural, with memory:  island 42: 29 / 94 d / 0 (20 thirst deaths in training)
    FIRST NORMAL WINTERS SURVIVED, on 2 of 3 islands, by the neural brain without memory.
    On the training island it had more bad dreams at first (island 42: 50 vs 24) but
    island 5 reached level 4 (normal winters) for the first time. Decision (Dennis's
    rule, keep whichever does better): neural brain, memory over time switched off.
    Also seen: runs slow down a lot as a world gets older (to look into).

56. Why runs slowed down as worlds got older (Nov 21). An 800-day-old island ran at 51
    ticks/sec vs 233 when new. Cause: things pile up where he lives. He had 139 things
    within reach, 63 of them handfuls of sand on his own tile (he scoops sand and drops
    it; sand never went away). Every thing in reach adds ~7 choices to weigh each tick
    (grab, eat, hit with either hand, ask, say, put onto), so ~1,000 choices a tick.
    Fixes: (1) world rule: a dropped handful of loose sand/soil/clay blends back into the
    ground in about 10 days (fired clay stays), like fallen sticks rotting away;
    (2) speed-only changes that make exactly the same choices (tested: same result,
    bit for bit): skills matched against choices sorted by act, word strength worked out
    once per tick, the shared part of every choice's senses built once, the neural
    network's inputs filled in one numpy step. The same old island: 51 -> ~178 ticks/sec
    once the pile had blended away (about 30 days).

57. The "getting better" drive (Nov 21). Idea: instead of hard-coding what to practise,
    make progress itself feel good. Each skill keeps a fast and a slow average of how
    often it works; when a use works and the fast one is above the slow one, the gap is a
    small reward on the curiosity feeling. It fades as he masters the skill.
    Neural brain with vs without it (training island, then 360 days in a normal world;
    bad dreams / longest life in the normal world):
      island 42 (1,000 training days): with 25 / 94 d, without 25 / 93 d
                (training: with 36 bad dreams, without 58)
      island 5  (800 training days):   with 21 / 107 d, without 12 / 123 d (1 life of a year+)
      island 7  (800 training days):   identical runs; he never reused a skill
                successfully, so the drive never switched on
    Not better, so it's off (code kept, learning.MASTERY). Lesson: a drive to improve
    only helps with skills he already tries; it can't make him start one.
    Worry: these normal-world results are much worse than entry 55 (6 / 7 / 17 bad dreams
    then; 25 / 12-21 / 23 now). The speed changes were proven identical, so the suspect is
    the new loose-earth rule (entry 56). Being tested next.

58. Was the loose-earth rule to blame? (Nov 21) Same neural brain, rule switched off:
      island 42 (1,000 training days): 6 / 187 d / 2 lives of a year+, exactly entry 55
                (with the rule: 25 / 94 d / 0)
      island 5 (800 days): 22 / 101 d (with the rule: 12 / 123 d)
      island 7 (800 days): 24 / 100 d (with the rule: 23 / 98 d)
    Totals 52 vs 60 bad dreams: not clearly worse, so the rule stays (it's the speedup).
    What made 5 and 7 worse than entry 55 was the shorter training (800 vs 1,000 days).
    Lesson: winter survival is still fragile; one small world change can flip a whole
    island between 6 and 25 bad dreams. Only totals over several islands mean anything.

59. Readiness check on 4 new islands (Nov 21; 11, 13, 17, 23; neural brain, 1,000 days
    training island, then 240 days in a normal world; `python -m sim ready`): 0 of 7.
      longest life        94 / 100 / 95 / 93 days (needs 120)
      fire with a skill   1 / 3 / 0 / 0 times (needs 10)
      latest exam         67 / 61 / 70 / 61 (needs 75; newborn ~33)
      new materials       0 / 1 (ash) / 0 / 0 (needs 3)
      bad dreams, last 120 days  8 / 6 / 8 / 10 (needs under 3)
      learned words       9 / 9 / 9 / 10, "fire" missing on every island
    Cold caused most deaths (9-15 per island). In training no island got past level 3
    and none graduated. The same wall everywhere: fire. He barely makes it, so he never
    learns the word, never makes charcoal or pottery, and can't get through winter.

60. Teacher demonstration: how a fire is made (Nov 21). Why: on islands 23 / 11 / 17
    he hit things together 250-700 times in 120 days but almost never with a spark stone
    (11 / 0 / 46 times), though 1-3 lie within 10 tiles; the 3 sparks he made had
    nothing dry nearby; 0 fires. The feeding demonstration can't help without a fire.
    Built: every other cold-night demonstration shows two new spark stones struck next
    to dry sticks until a fire catches (max 30 strikes), valued per strike (about
    +0.016 warmth on average; about half the time 30 strikes do nothing).
    Same test as entry 59 (islands 11 / 13 / 17 / 23, 1,000 days training, 240 normal):
      normal-world bad dreams  16 / 4 / 18 / 21 = 59   (without: 16 / 15 / 17 / 18 = 66)
      longest life             93 / 115 / 80 / 63      (without: 94 / 100 / 95 / 93)
      fire with a skill        0 / 0 / 1 / 0           (without: 1 / 3 / 0 / 0)
      readiness                1 check passed (island 13: 1 bad dream in the last 120 days)
    Island 13 changed completely: in 120 more days, 1,747 strikes with a spark stone
    (without the demonstration: 160), 494 sparks (29), 177 in winter, 161 with dry fuel
    nearby, 8 fires; training reached level 4 (normal winters). On the other 3 islands
    he still hardly holds a spark stone (0-42 strikes), so the demonstration has
    nothing to work with. Kept (fewer bad dreams in total), but the next wall is
    picking up the right stone and having something dry next to it.

61. "Dry fuel within reach" sense (Nov 21). Why: entry 60 showed his sparks almost never
    had anything dry next to them. Built: a 6th situation sense, how many dry burnable
    things lie on his tile and the 8 around it (where a spark lands), part of every
    choice. Old saved brains convert on load (new slot starts at 0); with the sense off
    behaviour is bit-identical to before (checked by fingerprint, new and old saves).
    Same test as entry 60 (islands 11 / 13 / 17 / 23, 1,000 days training, 240 normal):
      normal-world bad dreams  15 / 16 / 37 / 22 = 90   (without: 16 / 4 / 18 / 21 = 59)
      longest life             96 / 94 / 81 / 63        (without: 93 / 115 / 80 / 63)
      fire with a skill        1 / 0 / 0 / 3            (without: 0 / 0 / 1 / 0)
      readiness                0 of 7                   (without: 1 check on island 13)
    In 120 more days: 0 fires on every island (without: 8 on island 13); island 13 no
    longer strikes spark stones at all (1,747 before), island 17 only 18 times.
    One more number to weigh seems to have pulled his learning away from the one habit
    that worked. Off (learning.FUEL_SENSE = False), code and slot kept.

62. Fire-stone instinct (Nov 21). Why: on 3 of 4 islands he hardly ever held a spark
    stone. Built (an instinct, Dennis's table): he remembers how things look that made a
    spark or fire (his own strikes, or the teacher's demonstration; a brain that has
    seen neither feels nothing). When cold, things in reach with that look pull at his
    hand, and places where he saw them pull at his feet (half as strong). Warm, or
    already holding two: no pull. Off is bit-identical to before (fingerprint).
    Same test as entry 60 (islands 11 / 13 / 17 / 23, 1,000 days training, 240 normal):
      normal-world bad dreams  16 / 7 / 16 / 18 = 57   (without: 16 / 4 / 18 / 21 = 59)
      longest life             95 / 116 / 95 / 90      (without: 93 / 115 / 80 / 63)
      fire with a skill        1 / 7 / 0 / 32 = 40     (without: 0 / 0 / 1 / 0 = 1)
      readiness                2 checks: fire on island 23 (32 times), exam on 17
    In 120 more days: island 23 struck spark stones 739 times (before 15), 220 sparks,
    3 fires; island 11 82 strikes, 34 sparks (before 0). But island 13, the one that
    took up the demonstration last time, did no spark-stone strikes this run (before
    1,747; it made fire with a skill 7 times in the 240 days though), island 17 none.
    Kept: about the same bad dreams, longer lives on every island, 40x the fires made
    with a skill. Cold is still the top cause everywhere; no winter survived in a normal
    world. Switch: learning.STONE_PULL.

63. Fire-stone instinct checked on 4 NEW islands (Nov 22; 29 / 31 / 37 / 41, same test,
    with vs without the pull, same seeds):
      normal-world bad dreams  13 / 27 / 18 / 16 = 74   (without: 13 / 24 / 12 / 15 = 64)
      longest life             96 / 56 / 96 / 96        (without: 96 / 58 / 94 / 94)
      fire with a skill        0 / 13 / 2 / 0 = 15      (without: 0 / 3 / 1 / 0 = 4)
      readiness                fire passes on 31, exam on 29 (without: exam on 29)
    Island 29 ran exactly the same both ways (he never saw a spark or the fire demo
    take hold there, so nothing pulled). Over all 8 islands (entries 62 + 63): fire
    with a skill 55 vs 5 times, bad dreams 131 vs 123. So it reliably gets him making
    fire, but making fire doesn't yet keep him alive: he still dies of cold next to the
    fires he makes. Kept on, since fire is the first step and the next instinct
    (feeding a fire) needs fires to work on; to be re-judged with it.

64. Fire-feeding instinct (Nov 22). Why: entry 63 showed he makes fires and still dies
    of cold beside them. Built: he remembers how things look that went onto a fire and
    kept it going (the teacher's stick demonstration, or his own puts that made a fire
    grow). When cold with a fire next to him, a held thing with that look pulls toward
    being put on the fire, and one lying in reach pulls at his hand (half as strong).
    Off is bit-identical. Same test as entry 62 (islands 11 / 13 / 17 / 23), on top of
    the fire-stone instinct:
      normal-world bad dreams  16 / 13 / 16 / 21 = 66   (without: 16 / 7 / 16 / 18 = 57)
      longest life             95 / 95 / 95 / 77        (without: 95 / 116 / 95 / 90)
      fire with a skill        1 / 9 / 0 / 15 = 25      (without: 1 / 7 / 0 / 32 = 40)
    Islands 11 and 17 ran exactly the same as without it: there he was never cold next
    to a fire with fuel at hand, so nothing pulled. He did learn the look (1-3 fuel
    looks per brain, from ~550-880 demonstrations). On 13 and 23 the runs changed and
    came out worse. Off (learning.FEED_PULL = False), code kept. The gap is earlier than
    feeding: he rarely ends up beside his fire with a stick in hand at all.

65. New direction and reeds (Nov 23, Dennis). Goal is now understanding (physics,
    chemistry, biology) more than surviving winter; exams are the main score. Reeds grow
    on wet ground by fresh water and spread along it; general rules: pounding a stringy
    thing splits it into fibre, loose fibres twist into cord (4+ into cloth, worn: warmer
    than a grass bundle), wet stems pounded as a layer mat into a piece that dries on the
    ground into a sheet. First test crashed when a reed patch burned (no fuel value for
    reeds): fixed, with a test.

66. Plant biology: seeds, and a drought bug fixed (Nov 23). Every fruit holds a seed;
    fallen fruit that rots away leaves it in the ground; it sprouts only on moist soil/clay
    (sand rarely), warm enough, with room; in winter it waits; too long and it dies; the
    young bush is its parent's kind. Bushes spread only by seeds now and drop some fruit in
    autumn. Found: a dry spell used to kill almost every bush and tree (386 -> 42 bushes,
    612 -> 113 trees in 30 days, in the old code too), so all earlier training happened in
    a world nearly out of food. Fixed with general rules: wilting before dying (deep roots
    last longer), ground by fresh water never fully dry, life spans, no young trees in deep
    shade, nothing sprouting or spreading in winter. Over a year now: bushes ~250-300,
    trees ~1,300, reeds ~550.

67. Slow-change memory and biology exams (Nov 23). His world model only guesses what an
    action does at once; life is slow. New way his brain learns (slowmodel.py): he
    remembers spots he stood on and, coming back a day or more later, guesses how they've
    changed (plant, size, fruit, things lying there, wet ground), then sees; wrong guesses
    are interesting. New sense: how wet the ground under him looks. Biology exams
    (bioexams.py) every 30 days, read only, in tiny scratch worlds: seeds on wet soil /
    dry sand / in winter, fruit rotting away, bushes in a dry vs watered summer, fruit on
    a bush in spring, a reed away from water. A brain expecting nothing scores ~75.

68. World dictionary (Nov 23, Dennis). When a thing is within reach, its name (words.json)
    comes to mind by itself, at most one name every 8 ticks and the same one only once a
    day; it goes into his word memory as if the teacher had answered "what's that?". Under
    each name only his own experience is written (what he did to things he calls that and
    what happened); a thing he avoids stays "seen N times", nothing more. No definitions,
    no Earth knowledge. 20 days on island 13: 7 names; "water: drank 43x, thirst better
    28x"; some notes land under a wrong name (his own guess), e.g. "book: ate 39x".
    `python -m sim dictionary`. Switch: dictionary.DICTIONARY.

69. Biology, made fair and learnable (Nov 23). After entry 67 his biology score was BELOW
    a brain expecting nothing (42 vs 62 on islands 13 and 29): he had learned "places stay
    the same" and the exam was mostly "no" answers. Changes: (1) exam balanced, 10
    questions, half yes / half no, two baselines ("newborn" expects nothing, "no change"
    expects every spot to stay; both ~50); (2) teacher time-lapse pictures, 3 a day, a
    random spot and how it looked days later (never one of the exam's scenes); (3) the
    slow memory got its own small neural network (starts at zero) and goes back over
    recent examples; he can see water right next to a spot. Bug found: in "dry ground"
    scenes the spot started out looking wet (a new plant starts moist), so wet vs dry
    could never be learned; fixed. Tried and dropped: the teacher picking the scenes he
    gets most wrong (60 vs 65, skews what he learns).
    240-day lives on islands 11 / 13 / 29 / 31 (last exam, bad dreams in total):
      everything on          biology 64 / 65 / 64 / 67   physics 74 / 60 / 58 / 50   dreams 75
      no neural slow memory  biology 60 / 70 / 57 / 55   physics 67 / 62 / 79 / 68   dreams 78
      no slow memory/pictures biology 50 / 49 / 54 / 51  physics 75 / 59 / 56 / 82   dreams 78
    Kept everything on. Physics averages lower with everything on (60 vs 68-69) but swings
    50-82 between islands in every version; to watch.

70. Reasons to learn words (Nov 23, Dennis: "persuade him to start learning words").
    Built: (1) the teacher's praise after a correct word feels a little good; (2) a word he
    knows well whose thing helped a pressing need (his own dictionary notes) comes to mind
    and the places he saw that thing pull at him. 240-day lives on islands 11/13/29/31/37/41,
    with vs without (totals):
      words learned   50 vs 55      words said    4,265 vs 4,490
      asked "what's that?"  531 vs 307 (+73%)     bad dreams  108 vs 110
      biology avg ~60 vs ~65.5      physics avg ~59 vs ~58.5
    The recall pull acted for only 2-3 words per island. He asks more but doesn't learn
    more. Off (learning.WORD_REASONS = False), code kept. Next: find out why ~700 words
    said per life give only ~8 learned (what he says them at).

71. Word investigation (Nov 23): what does he say his words at? Every word said over a
    240-day life on islands 37 / 11 / 29 was recorded (watch only):
      right, but the word is already learned   75% / 76% / 91%
      wrong word (memory mix-up)               10% / 11% /  1%
      the thing has no name in words.json      10% /  9% /  5%
      right and still counting toward learning  5% /  4% /  3%
    He isn't failing at words: he says them right and keeps practising them. He has run
    out of words to learn. By about day 60 he has learned nearly every named thing he meets
    (10-11); the counting uses fall to almost none in the last half of life (e.g. 23, 9, 1,
    3 per quarter). words.json names only 19 things, several he rarely meets (fire, pot,
    coal, metal). Mix-ups are mostly ground that looks alike (dirt / sand / clay). Most
    "no name" cases are reeds (he calls them "tree") and bundles / charred sticks.
    So the motive tests of entry 70 couldn't work: there was nothing left to learn.

72. More words to learn (Nov 23, Dennis: "do both, you pick the names"). (1) New thing
    names in words.json (Claude's picks, Dennis can change any): reed, thread (fibre), rope
    (cord), cloth, mat (pressed reeds), sheet, bundle, rock, char (anything charred).
    (2) The teacher names what happens: right after his own action causes a spark, fire,
    sickness, hurt, glow, sharper edge, change, or eases hunger/thirst/cold, it says the
    event word (spark, burn, sick, hurt, glow, sharp, change, full, drink, warm) until he
    has learned it. He links it to how that moment felt/looked to him, and can say an event
    word about "what just happened" (within 3 ticks); the teacher judges it like a thing
    word. 240-day lives on islands 11/13/29/31/37/41, narration on vs off (both with the
    new names):
      words learned  74 vs 64 (event words: drink 2x, change 1x)
      bad dreams     105 vs 121       biology avg ~66 vs ~67     physics avg ~69 vs ~71
    Without narration the new names alone already lift words from 55 (entry 70) to 64.
    Kept (language.NARRATE). Event words are still hard: he has to say one within 3 ticks
    of the event.

73. Easier event words? (Nov 24). Watching 120 days on 3 islands: he hears event words a
    lot (the teacher said "drink" 339x on island 37) and is usually right when he says one
    back (35 of 45), but he rarely tries within the 3-tick window; only drink, full, sick
    and change ever come up early in life. Tried a 16-tick window ("what just happened" =
    the last ~4 hours). 240-day lives on islands 11/13/29/31/37/41, window 16 vs 3:
      event words learned 10 vs 4   all words learned 73 vs 74
      bad dreams 122 vs 105         biology avg ~62 vs ~66   physics avg ~71 vs ~69
    More event words but no more words overall, and more bad dreams. Kept the 3-tick
    window (language.EVENT_WINDOW).

74. Winter physics (Nov 24, Dennis: "winter physics first"). General rules: fresh water
    freezes below 0, sea water (salty) below -4; thick ice can be walked on, nobody can
    drink through ice; hitting ice with something hard breaks a hole and a piece comes
    loose; rain below 0 falls as snow that piles up, makes walking tiring and melts when
    it warms; ice and snow can be eaten (a little thirst, chills him). He sees ice on water
    and snow on the ground; words "ice" and "snow"; 5 winter questions in the slow exam,
    2 physics experiments (drink from a frozen lake, break ice); viewer shows real ice/snow.
    240-day lives on islands 11/13/29/31/37/41, with vs without:
      bad dreams 149 vs 110 ("thirst and cold" becomes the top cause: frozen water)
      biology vs a brain expecting nothing: 68 vs 56 (+12) with, 74.5 vs 67 (+7.5) without
      physics avg ~71 vs ~66
    Discovered by himself (of 6 islands): drinking ice is "hard and cold" 6, scooped snow
    6, walked onto ice 4, broke a hole in ice 2. Winter is a third deadlier but there is
    more to understand, and he understands more of it. Left on (world.WINTER_PHYSICS);
    Dennis to decide (main world vs training island first).

75. Dennis's laptop run (Nov 24), code before winter physics and animals (reeds, seeds,
    living bushes/trees, narrating teacher): 1,000 training days + 240 normal days on
    islands 11/13/17/23: normal-world bad dreams 10 / 17 / 16 / 16 = 59 (the last
    comparable run on these islands: 57), longest lives 107 / 92 / 94 / 94, cold the top
    cause everywhere, training winter level 3 at most, never graduated.

76. Animals, biology part 2 (Nov 24, sim/animals.py). Grazers (eat grass, browse bushes
    and trees when hungry, run from hunters and from anyone coming close), hunters (catch
    grazers, eat carrion, fish at the water's edge when no grazer is near, may bite whoever
    is next to them when starving or after being hit), fish (lakes and rivers). All age,
    get hungry, breed in spring/summer, die of hunger, age or being caught; young get their
    parents' size, speed, wariness and colour with small random differences (natural
    selection is free to happen). A creature killed by a blow leaves meat (raw makes you
    sick, heat breaks that down) and a hide (worn: warm). Adam senses creatures as
    "someone" (his brain's layout unchanged), can hit them and grab fish. Names deer,
    wolf, fish, meat, hide (Claude's picks). Balancing took several rounds (ecosystem alone,
    no Adam): hunters starved in winter; then ate every grazer and starved; fixed with
    crowding limits, hunter territory (no young within 8 tiles of another hunter), cover
    (grazers among bushes/trees are hard to catch), a 12% base catch chance, carrion,
    fishing, mate seeking. Over 4 years still 4 of 5 islands lost hunters by bad luck, so:
    newcomers walk in over thick sea ice in winter while their kind is scarce (winter
    physics made that possible). Then all 5 islands kept all three kinds for 4 years
    (lowest hunters 1-6, grazers 8-25, in waves).

77. Frost weathering (Nov 24, Dennis). Dennis's laptop run showed "stone: seen 5 times" in
    1,240 days on island 11: no stones near where he lives, so no fire, no reed fibre (he
    hit reeds 3,204 times, never with anything hard), no new materials. Rivers only dropped
    pebbles when the world was made. New process: in freezing weather a stone now and then
    breaks off bare rock (a spark stone only where that rock gives sparks), rolls downhill
    and is carried down by rivers (max 600 per world). One year on island 11: 158 stones,
    ~100 of them on soil, rivers and sand, 34 spark stones.

78. Adam with animals and frost (Nov 24). 240-day lives on islands 11/13/29/37:
      everything on   bad dreams 95  words 56  biology ~68.5 physics ~62.5  made fibre (2 islands)
      no animals      bad dreams 102 words 49  biology ~64.5 physics ~63    made nothing
      no frost        bad dreams 84  words 56  biology ~67.5 physics ~66.5  made nothing
    Animals: no harm (a wolf bit him on all 4 islands, no injury deaths; he hit fish
    everywhere, caught one by hand on island 37) -> switched ON (animals.ANIMALS). First reed
    fibre ever, only with frost on, on the two islands where he met stones (34 and 62
    days). Frost's effect on bad dreams is unclear in one winter (stones met varied 0-197
    by island); kept on. No fire with a skill in any version. "Thirst and cold" (frozen
    water, HISTORY 74) is 62-75 of the bad dreams in every version.
    Note: old saves start with no animals; grazers and hunters arrive over thick sea ice
    in winter (fish don't).

79. Reading (Nov 24, Dennis: "work on reading"). Winter work stopped for now (ice and snow
    off, world.WINTER_PHYSICS = False; normal seasons stay; frost weathering still works;
    exams skip winter questions while off). Measured reading on islands 11/13/29/37 over
    240 days: he only ever saw writing while holding a book, and held one 0 / 2 / 11 / 0
    days; levels 1 / 1 / 2 / 1, letters known 1 / 5 / 8 / 0 (level 3 needs 12-14).
    Built everyday writing (language.EVERYDAY_WRITING): the teacher's words and names that
    come to mind are also seen written in this world's letters (like labels a parent points
    to); from level 3, after something his action caused, a short written sentence about it
    (like a book page's). Same 4 islands: level 4 on all by day 60; 19-20 letters; 1,700-
    3,000 written words and 540-930 sentences seen; sentence understanding 0.92-1.0.
    Honest limits: he can sound out any word (one letter = one sound here) but understands
    only his ~20 words; the level 3->4 test is easy (everyday sentences contain the event
    word itself); he still rarely holds a book, so he has barely seen Faraday's text, and
    almost every word in it is unknown to him. The limit is now vocabulary, not letters.

80. Honest reading test and real English (Nov 24, Dennis: "do step 1 then train him on
    real English"). (1) The sentence test (reading level 3->4) now scores only from the
    words before the result, and fairly: does the result he expects most (spark, fire,
    sharper, glow, sick, change) match what really happened? (The first try, dropping the
    result word but keeping the old average over 10 results, still gave 92-100%: guessing
    "probably nothing" scored high.) Islands 11/13/29/37: level 4 on day 180 / 120 / 60 /
    120 (was day 60 everywhere), fair scores 73-100% over life. Most everyday sentences are
    about a few common results, so a harder test needs more varied sentences.
    (2) Real English (sim/english.py): a part of his brain that learns English from nothing
    by guessing the next word in TinyStories (simple children's stories, knowledge given
    from outside his world), numpy, 8,000 words, ~2.7M numbers, saved next to his save.
    Tools for the laptop: tools/get_english.py (the stories can't be downloaded from this
    cloud session), tools/train_english.py (resumable, ~110M words a night on one core);
    `python -m sim english`. Tested on a small made-up text: it learns the patterns, saves
    and resumes. Real training: Dennis's laptop.

81. First English-to-experience connection (Nov 24, Dennis: "go"). Inspection found
    the story model only counted frequently seen words as familiar while reading;
    nearest words in its report came from stories, not Adam's world memories. Built
    `sim/grounding.py`: a small learned map from three ordered caption roles (tool,
    action, target) to the outcomes he observes. English's word vectors are features,
    never answers. Starting weights contain no facts; no result word is an input.
    Every 12 ticks, from reading level 3, pairs captions he can actually decode with
    his own action's result, INCLUDING no event. Does not change actions, rewards,
    physics learning, or reading grades. Switch grounding.GROUNDING; kept on only as
    this separate observational learner. Saved with his existing brain; old saves
    start empty here, keeping their other memories. The story file is only read.

    Controlled demonstrations: 640 per seed, then 32 NEW scenes per question on
    seeds 11/13/29/37, ten existing experiment setups; evaluation never updates the
    learner. Smaller mean squared error is better (not a comprehension percentage):

      island               11       13       29       37
      story-vector bridge  .1113    .1238    .1106    .1171
      no-caption mean      .4900    .5104    .4726    .5030
      shuffled pairings    .5272    .5687    .4863    .4987
      random-word vectors  .0900    .1044    .0908    .0976

    Honest result: captions help predict their associated outcomes; this does NOT
    establish a benefit from English story meanings (random vectors do better),
    novel task comprehension, or general scientific understanding. Train/test use
    different objects/scene seeds, but the same caption types. Captions cannot tell
    plain vs spark stones, wet vs dry grass, safe vs poisonous fruit apart; they do
    not describe those properties. Those failures stay visible in the report.

    Separate ordinary-play runs: four NEW 48x48 neural islands, 60 days each, using
    a read-only copy of Dennis's trained English. Reading levels 4/4/3/3; paired
    observations 192/129/180/214. No reading skills were preloaded in these runs.
    These counts prove the connection receives experience, not that autonomous
    grounded prediction is already good. Dennis's saved world was not used or changed.

    Validation: seven new tests cover learning from outcomes, ordered roles, read-only
    predictions, unchanged English weights, saved vector stability after more story
    training, old/new learning and neural save compatibility, reading/switch gates,
    and a seeded on/off world-and-choice comparison. Full suite: 102 tests pass.
    The installed Anthropic SDK emits an unrelated destructor warning during its
    existing no-key test; the test passes. See notes/grounding-results.jsonl.
    Read-only command: `python -m sim --save saves/world.json.gz grounding --action
    eat --target water`. A save with no paired observations reports no prediction.
    Reproduce: `python tools/grounding_test.py --english saves/world.english.npz
    --live-days 60`. Next: richer observed captions and held-out combinations;
    do not let this first bridge steer his actions yet.

82. Varied demonstrations (Nov 24, Dennis approved). Built `sim/teaching.py` behind
    teaching.VARIED_DEMOS: twice a day, a scratch actor tries a sampled action on
    sampled things. Materials: plain/spark stones, sticks, grass, fruit, clay, sand;
    targets: another item, a fire, fresh/sea water, plants; wet/dry surroundings and
    waits 0/1/4/8 ticks. Hitting and eating include failures and no change; the world
    computes outcomes, not a table of correct answers. Private RNG, no items placed
    in the real world. The teacher names what is shown, providing spoken/written
    labels for his senses, not laws or recipes. Existing picture/sentence machinery
    learns from the observation; the separate grounding learner gets decoded caption
    roles, never the result word. No reading pass marks changed. Teacher pictures now
    keep their source so a later copied skill is not falsely called a book discovery.
    Existing saves keep loading; demonstration counts and sources are saved.

    Matched new neural islands, 48x48, 60 days each, existing books/cold demos stay:

      island                 11      13      29      37
      physics, before        66      46      60      42
      physics, varied        66      67      68      64
      biology, before        61      68      68      56
      biology, varied        60      63      66      64
      bad dreams, before      1      14       2       2
      bad dreams, varied      2       4       2       0
      reading level, before   4       4       3       3
      reading level, varied   3       4       4       4
      grounded pairs before 192     129     180     214
      grounded pairs varied 293     317     377     345

    Means: physics 53.5 -> 66.25; biology unchanged 63.25; bad dreams total 19 -> 8.
    No uniform improvement: island 11 has one more bad dream and has not yet got 30
    scored sentences (29); biology lower on 3 islands, higher on the fourth. Kept on
    for the physics, exposure and overall survival benefits; this is a short test,
    not evidence that winter is solved. More text seen is not comprehension.

    Controlled NEW-combination check, separate from the live islands: 768 random
    demonstrations per seed, with ALL clay/fire combinations withheld; then 64 fresh
    clay/fire scenes. No books or action experience can teach that pair here. Ask the
    physics model if clay changes; evaluation never updates it. Squared error for
    seeds 11/13/29/37: .2646 / .2544 / .2899 / .2238, versus untrained .25 each.
    Average .2581: no reliable transfer to this unseen material/target combination.
    The live exam gains show better predictions for fresh objects, not general
    reasoning about unseen combinations. Text roles still omit visible conditions
    such as wet/dry; more examples cannot fix that ambiguity by themselves.

    Dennis's OWN saved Adam (the older learning brain), on a separate copy from tick
    50836, 60 more days to 56596, compared with the already-run no-varied continuation:
      reading level 3 -> 4; scored sentences 18 -> 38; letters 18 -> 19;
      grounded examples 282 -> 441; physics 61 -> 62; biology 59 -> 56;
      new bad dreams 8 -> 7. No real Faraday book text read on either copy.
    Original working save and trained English were not changed. No paid AI calls.

    Tests: repeatable scratch scenes, unchanged real-world RNG/state, diverse sampled
    actions/materials/outcomes, held-out combination excluded, disabled switch has no
    effects, original English weights unchanged, and save round trips/source labels.
    Full suite: 106 tests pass. Existing Anthropic no-key SDK destructor warning stays
    unrelated. Source-label bookkeeping was added after the four-island run; it only
    changes saved provenance text, not predictions, rewards, RNG or action selection.
    Raw results in notes/varied-demo-results.jsonl; saved-Adam trial summary in
    notes/varied-demo-saved-adam.json. Reproduce: `python tools/varied_demo_test.py
    --english saves/world.english.npz --days 60`. Next proposal: paired words for
    observed conditions, followed by controlled discrimination and transfer tests.

83. Words for wet/dry conditions (Nov 24, Dennis approved). Added labels in words.json
    and a separate PropertyWords learner in sim/properties.py. Teacher labels are
    paired with existing visible/touchable moisture, not hidden chemistry: items'
    dryness sense and plants' greenness/moisture sense. Clearly wet >= .7 and dry <=
    .3 are named by the TEACHER; the learner gets only the sensation and spoken word,
    starts with no meanings, and learns a small classifier. Renamed/inverted labels
    work in tests, demonstrating that the learner has no hard-coded wet/dry answer.
    Material identity is not an input: the moisture axis was already provided by the
    world's senses. This is learning a word for a sensation, not discovering water.

    Teacher names the conditions of demonstrated objects and nearby vegetation and
    shows the word written. From readable captions, Grounding can learn outcomes with
    an optional word for nearby vegetation. It keeps that context separate from the
    tool and target. The predicted label comes from the LEARNED mapping, never a
    hidden property or result word. Old no-context guesses are preserved by adding
    zero weights after the old bias row. Old meanings start empty. Stories/English
    weights stay unchanged. Switch: properties.CONDITION_WORDS; no new policy rules.

    Controlled tests on seeds 11/13/29/37:
      recognition: 200/200 teacher labels matched on each seed's held-out reed/clay
      cases after grass/stick examples; ambiguous teacher-label cases are not graded.
      Learner input is the existing moisture axis, so this is a narrow recognition
      test, not general object/scene comprehension.
      fire: 2,048 grass demonstrations per seed, fresh REED test scenes (512 wet,
      512 dry), new moisture levels and random growth. Compare the same captions with
      and without condition words, plus shuffled word/condition pairings with the
      same feature layout. Outcomes are computed by the world. Tests never train.

      island                 11       13       29       37
      condition MSE         .08121   .08096   .07843   .08458
      no-condition MSE      .08684   .09082   .08550   .09438
      shuffled-context MSE  .08678   .09210   .08596   .09288

    Means .08129 / .08938 / .08943: correctly paired condition words lower error
    about 9% against no context. Fire is stochastic; the learner is not always
    correct. Uniform wet/dry surroundings only: mixed patches and natural sentences
    remain untested. Shuffled-context checks were added after the initial live run
    began and executed separately; they do not alter the live teacher or world.

    Saved-Adam trial, from the same tick 50836 for 60 days, separate copy: reading 4,
    441 grounded examples, physics 62, biology 56, 7 new bad dreams: unchanged from
    the varied-demo trial without condition words. He paired wet 129 times, dry 94;
    moisture probes 0/.25 -> dry, .75/1 -> wet, .5 -> uncertain. His actual stone/stone
    fire guesses remain weak and nearly equal (dry .037, wet .036). The controlled
    learner's fire improvement must NOT be presented as this Adam already mastering
    fire. Original working save and English file unchanged; no paid AI calls.

    Matched live checks, 60 days on each of four new 48x48 neural islands, varied
    demonstrations ON in both arms, condition words OFF vs ON:
      physics 66/67/68/64 in both arms (mean 66.25);
      biology 60/63/66/64 in both arms (mean 63.25);
      bad dreams 2/4/2/0 in both arms (total 8);
      reading levels 3/4/4/4 in both arms.
    This addition has no measured whole-island benefit or regression over this short
    test. Kept on for the controlled language-to-outcome improvement and word meaning
    ability, while the main physics model/action policy stay separate. It has not
    repaired the earlier biology weakness.

    Biology follow-up (Dennis asked why 59 -> 56 in HISTORY 82): largest error
    increases were watered summer bushes (expected 1.00 -> .53, observed 1.00),
    reeds beside water (1.00 -> .54, observed 1.00), and spring seeds on wet soil
    (.86 -> .48, observed 1.00). Gains on dry/winter/rot questions offset most losses.
    Compared revisits 140 -> 129. These identify the questions behind the score
    decrease; different experiences are a plausible explanation, NOT an isolated
    causal finding. Details in notes/biology-exam-comparison.json.

    Validation: 112 tests pass, including arbitrary/renamed labels, missing meanings,
    context discrimination, old grounding weights preserving identical predictions,
    save round trips, read-only guesses and the disabled switch. Existing unrelated
    Anthropic SDK destructor warning remains. Raw controlled results and paired live
    results are saved separately; see notes/condition-controlled-results.jsonl,
    notes/condition-results.jsonl and notes/condition-saved-adam.json.

84. Varied plant-growth demonstrations (Nov 24, Dennis approved). New module
    sim/plant_teaching.py, behind PLANT_TIMELAPSE: two extra time-lapses per day,
    alongside the three existing general lessons. A shuffled 48-setup coverage cycle
    combines fruit/seeds, bushes, reeds, all four seasons, wet/dry ground and nearby
    fresh water present/absent. Soil/clay, initial growth and elapsed days vary. The
    4/7/11/17/23/29/37-day waits exclude the existing plant exam's exact durations.
    Outcomes come only from the existing world processes in private scratch worlds.
    No correct-answer table or action recipe is passed to Adam; main island and RNG
    are not altered by generating an example. His ordinary choices may later change
    through what he learns. SlowModel learns the observed comparison with counts=False
    (teacher pictures do not pretend to be his own revisits). Total/extra/plant picture
    counts persist in his brain; old saves load zeros without changing old weights.

    This session moved to a Linux cloud workspace. The current GitHub source was
    fetched; Windows saves and trained English were unavailable and untouched. Tests
    use new neural islands only, no English file and no paid AI calls. Biology uses
    numeric slow-change predictions; these tests do not establish text comprehension.

    Three matched arms, 60 days on each 48x48 island, seeds 11/13/29/37:
      baseline: the existing three general time-lapses/day;
      extra_general: same plus two extra general lessons/day (equal-dose control);
      plants: same plus two varied plant lessons/day.

      island                  11      13      29      37       mean
      biology, baseline       60      63      66      64      63.25
      biology, extra general  57      55      63      66      60.25
      biology, plants         58      71      68      63      65.00
      physics, baseline       66      67      68      64      66.25
      physics, extra general  71      67      72      58      67.00
      physics, plants         79      67      71      64      70.25
      bad dreams, baseline     2       4       2       0       8 total
      bad dreams, extra        2       4       0       1       7 total
      bad dreams, plants       2       4       1       0       7 total

    The three weak watered-bush/reed/sprouting questions: baseline mean 68.75,
    extra general 77.75, plants 71.83. Plant-focused lessons improved their average,
    but extra general lessons did better on those three while harming the full exam.
    Two plant-treated islands lost 2 and 1 full-exam points; the others gained 8 and
    2. These are modest, uneven results on four seeds, not proof of a universal gain.

    Longer-wait probe: eight plant/rot/fruiting cases, fresh clay scenes with 8 repeats
    each, waits 43/47 days beyond every teacher's maximum of 40. Existing general lessons
    and the new plant lessons therefore never demonstrate those waits. Natural revisits
    are not restricted, so this is transfer beyond teacher durations, not a claim of
    total novelty. Same plant families as training; no broader species claim. Evaluation
    reads predictions before observing outcomes, does not update any brain state, and
    keeps the original biology exam and pass marks unchanged.

      island                  11      13      29      37       mean
      baseline              65.72   58.50   58.50   67.74     62.62
      extra general         69.95   49.43   64.36   74.34     64.52
      plants                69.16   67.61   66.61   68.31     67.92

    Plant lessons improve this longer-wait check on all four islands. Kept enabled
    for modest full-exam improvement, better longer-wait predictions and no aggregate
    survival cost. This does not establish winter survival or make every biology
    prediction better. Raw rows (including per-question regressions and baselines):
    notes/plant-teaching-results.jsonl; summary: notes/plant-teaching-summary.json.

    Found a separate input limitation while checking mixed outcomes: SlowModel stores
    only "water nearby", dropping the body's existing water-wave/colour cues. In 32
    paired summer reed scenes (wet soil, wait 20 days), 31 lake/sea pairs have IDENTICAL
    slow-model inputs, yet reeds survive 32/32 beside fresh water vs 11/32 beside the
    sea under the current rules. Some sea scenes change during the run; no new water
    physics was added. This is an observed information bottleneck, not proof that it
    caused HISTORY 82's saved-Adam score drop. The new focused lessons use fresh water;
    improved exam/longer-wait scores must not be presented as understanding salt water.
    Read-only diagnostic and an explicit shared-input example are recorded in
    notes/plant-input-diagnostic.json. Next proposal: retain existing visible water
    differences in biology memory, preserve old saves and test discrimination/transfer.

    Five new tests cover repeatable scratch scenes, unchanged real world/RNG, setup
    coverage excluding exam waits, observation-only learning without policy/physics
    updates, disabled-switch behavior and old/new save round trips. Full suite: 117
    tests pass. Reproduce paired tests with one-thread NumPy settings:
    python tools/plant_teaching_test.py --days 60 --workers 2
    Diagnostic only: python tools/plant_teaching_test.py --diagnose-inputs

85. Retaining visible water cues in biology (Nov 24, Dennis approved). Added the
    existing flow/waves/colour observations to SlowModel, not hidden salt/fresh labels
    or a rule about plants. The 5 appended input fields are behind WATER_CUES.
    New neural input rows start at zero; original seeded rows and time inputs keep
    their positions. This preserves old guesses before further learning. Old replay
    examples and remembered places are kept, padding missing cues with zeros instead
    of inventing their past water type. Older replay targets can have fewer channels;
    only recorded targets receive a training error. The off-switch masks cached/replay
    features as well as new observations. Existing snow/ice output migration remains.

    The terminal disconnected mid-preparation (exec transport closed; then no usable
    environment). Cause was not reported; do not attribute it to laptop power or code.
    After the environment returned, Get-Location/Python 3.12.10/print succeeded with
    exit 0. Only the SlowModel edit had survived; test files were recreated. No untested
    active feature was pushed during the interruption. Work then finished on Windows.

    Seven new unit tests cover visible cues/off-switch, absent/short observations,
    zero new network rows, preservation of old predictions/replay/places, modern save
    round trips, older shorter output vectors, and masking cached/replayed cues.
    Full release suite: 124 tests pass. The existing unrelated Anthropic SDK no-key
    destructor warning appears, but does not fail tests. A read-only check of Dennis's
    working world retained all 258 replay memories and 31 remembered places. Source
    save SHA-256 stayed unchanged. No English retraining and no paid AI calls.

    Controlled comparison: same 256 summer reed examples per seed (128 paired lake/sea
    scenes) at 20 days, then 128 fresh test scenes at 13/27 days. Four seeds 11/13/29/37.
    Outcomes come from world rules; evaluation never updates the learner. Mean MSE:
      no cues .23559; visible cues .13593 (42.3% lower).
    New visible inputs distinguish all 32 lake/sea input pairs in the diagnostic;
    previously 31/32 pairs were identical. This repairs an information bottleneck,
    not general science understanding. The controlled examples concern reeds in
    uniform wet summer soil, not every biological setting.

    Matched ordinary lives: four new 48x48 neural islands, 60 days, same existing
    teachers INCLUDING plant time-lapses in both arms. No saved Adam is trained.
      island                11       13       29       37      mean/total
      biology, cues off     58       71       68       63       65.00
      biology, cues on      60       71       63       62       64.00
      physics, cues off     79       67       71       64       70.25
      physics, cues on      73       67       69       64       68.25
      bad dreams, off        2        4        1        0        7 total
      bad dreams, on         3        4        2        0        9 total
    Fresh water-probe MSE after these lives: .35817 -> .27311 (23.7% lower).
    Longer-wait score: 67.92 -> 65.82. Extra water information helps the narrow probe
    but harms broader averages here. Therefore WATER_CUES is OFF by default. Keep
    code/results for review, not as a claimed overall improvement. Next proposal:
    investigate interference/learning effects before enabling it on Dennis's Adam.

    Compatibility masks/short-target handling were completed during the experiment;
    for the modern fixed-length, fresh-start experimental data they leave the same
    values/gradients. The final off-default configuration was tested by the release
    suite. Do not claim this was tested by overwriting or promoting a main save.
    Reproduce: python tools/water_cue_test.py --days 60 --workers 2 (one-thread NumPy).
    Controlled only: add --controlled-only. Raw results and summary:
    notes/water-cue-results.jsonl and notes/water-cue-summary.json.

86. Claude review #1 follow-up (Nov 24, Dennis approved). Teacher pictures now teach
    words/writing without adding scratch objects to Adam's personal dictionary or
    delaying real-world lookups. Existing entries stay intact. Clarified that plant
    waits exclude plant exam durations, not snow questions. One regression test
    checks teacher word learning, unchanged dictionary/timing, and real lookups.

    Earlier 60-day, 48x48 results are quick checks, not winter evidence or final
    keep/drop evidence. Prepared 240-day, 96x96, four-seed plant validation with an
    equal-dose general control (12 islands); it has NOT run. WATER_CUES stays off.
    Runner accepts --size and defaults to 240/96; its internal legacy callers keep
    their explicit short-run setup. PowerShell launcher saves separate logs/results.
    Full suite: 125 tests pass. Short runner smoke check is not a science result.

87. Longer plant test completed on Dennis's laptop (Nov 24). All 12 expected runs
    reached 240 days on 96x96 islands, seeds 11/13/29/37. Earlier 10-row attempt
    was incomplete and is not pooled with this repeat. Four relevant source files
    match the published workspace. Mean scores / total bad dreams:

      lessons               biology   physics   dreams   longer-wait
      existing                62.00     70.00       74         65.52
      extra general           64.75     72.50       75         66.58
      extra plant             60.25     66.25       76         61.39

    Plant lessons lower physics on all four islands. Disabled PLANT_TIMELAPSE by
    default; code retained. This reverses the provisional 60-day keep decision.
    Original general lessons stay; extra-general lessons are not enabled merely
    from their higher mean. Varied physical demos were present in every group and
    are not independently validated here. No cause of interference is proven.
    Full suite: 125 tests pass. Raw data/source hash and summary are in
    notes/plant-teaching-long-{results.jsonl,summary.json}. No saved Adam/English
    was changed and no Claude handout was written (Dennis's latest instruction).

88. Investigated forgetting in four scratch learners (Nov 24, Dennis approved).
    After 360 general lessons, identical clones get 360 further observations.
    Unseen general-scene mean absolute error (lower is better):

      before more lessons     general only   plants only   mixed 3:2
                 .12820             .11086        .14869      .12558

    Plant-only teaching replaces all old replay examples and can harm general
    predictions. Keeping old examples reduces that block's error to .12252.
    But general-only teaching also evicts the old examples and improves: eviction
    alone is not the explanation. The normal 3:2 mix does not worsen the starting
    average. Keeping all old rows in that mix helps general error slightly but
    hurts plant error and helps general on only 2/4 seeds. This does NOT isolate
    the cause of the longer world-test losses or validate a live replay fix.
    No production learning changes. Plant lessons/water cues remain off. Existing
    125 tests pass; harness checks identical clones, separate scene seeds and
    read-only evaluation/source worlds. Script: tools/plant_memory_test.py;
    results/summary in notes/plant-memory-*. No saved Adam or handout changes.

89. Traced biology during eight normal lives (Nov 24, Dennis approved). Four seeds,
    240 days, 96x96, plant lessons off/on. The same 80 read-only scratch scenes are
    checked throughout; all eight ordinary biology/physics/dream results exactly
    reproduce entry 87. Fixed-question mean scores:

      day                 30       60      120      240
      existing lessons  61.96    64.33    67.16    61.73
      extra plant       62.07    61.63    57.81    60.46

    Six of eight largest single-update drops happen before replay fills. Teacher
    updates have positive net immediate effects on this test; revisits negative,
    especially in plant runs. These include normal replay and do not isolate the
    full causal effect of teaching on later choices/experience.

    Found an input ambiguity too: 55/96 paired scenes have identical model inputs
    but different outcomes when ground is kept wet versus allowed to dry. Initial
    scenes match; two other pairs differ in final warmth and are excluded from
    that count. Hidden future conditions can make observations conflict, but this
    does not prove the cause of the whole regression. No model/exam/reward changes.
    Observer transparency/read-only checks pass; full suite: 126 tests pass.
    Scripts: tools/biology_{trace,conditions}.py and tools/summarize_biology_trace.py;
    raw results and summary: notes/biology-trace-*, notes/biology-conditions.json.
    Saved Adam/English and Claude handout remain untouched.


90. Prepared Candidate8 conditional-lab integration on a proper descendant of published
    1b0b29c (November30). Both experimental switches remain OFF. Separate nonlinear
    dry/wet RLS heads and supplementary labs preserve ordinary general learning;
    hardened schema3 validation rejects invalid covariance and old experimental1/2 saves.
    Ordinary legacy saves remain supported.35 focused tests passed. Two isolated copies
    of actual saved worlds (including the trained English companion) match baseline
    load/roundtrip/initialized predictions and one-tick OFF continuation. Original4
    world/English/position files retain their hashes. No live install, push, activation
    or training run. See notes/C8_INTEGRATION_REVIEW.md and source hashes for provenance.
