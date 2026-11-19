# Adam, stage by stage: prior work, likely failures, tests, and what to add (research, Nov 19 2026)

Collected by a research agent for Dennis. Web search worked; direct fetching of arxiv.org was
blocked in this session, so a few details come from search summaries and are marked
"(unverified)". No code was changed. Code facts below were read from the repo on Nov 19.

## Summary

- **Has anyone done the full thing?** No. Nobody has published one small learning brain,
  grown from scratch on a CPU, that survives a world, discovers fire and chemistry, learns
  words from a teacher, reads real books, and then builds working machines in its own world
  from what it read. All the pieces exist separately, mostly on big GPUs. The big
  "AI civilisation" projects (Generative Agents, Project Sid, Voyager, SIMA 2) all use a
  borrowed language model as the brain, which is exactly what Dennis rules out.
- **Closest relatives:** DreamerV3 (learns its own world model and plans inside it; got
  Minecraft diamonds with no human data, but on a GPU), Dynalang (puts words into the
  world model so it predicts language too), Branavan et al. (an agent that learned which
  sentences of a game manual matter just from winning and losing), RTFM (reading a rule
  text to beat new monsters), Hill et al. (one-shot word learning with a memory), and
  Avida (logic functions evolved step by step when simpler steps were also useful).
- **A concrete bug-like finding for stage 0:** when Adam drinks, sea water and lake water
  give his brain *exactly the same senses*. In `sim/bots.py` `_thing_features`, water is only
  `[1 if river else 0]` ("flowing or still"). His world model therefore cannot tell sea
  from lake, however long he learns. This alone can explain much of the ~330 salt-water
  drinks, and it also means the exam items "drink from fresh water" and "drink from the sea"
  ask the same question twice with opposite answers.
- **Top 3 for right now (stage 0):**
  1. **Give water its own look and a taste sense** (an ability, needs Dennis's OK because it
     changes his senses). Cheapest, most likely big effect on sickness.
  2. **"Aftermath memory": learn what each event is worth over the next hours**, from his
     own experience, and use it when choosing (event-based credit; generalises the
     existing "what a skill did for me" tracking). Add one new thing he can notice: "the fire
     next to me got more fuel". This targets both salt water and feeding fires, and it
     differs from the failed "look further ahead for everything" attempt.
  3. **Replay for the decision heads, not only the world model** (Dyna-style), favouring
     moments with big surprises or big need changes. Cheap and fits the existing replay.
- **New tests worth adding to `sim ready`/exams:** salt-water drinks per 30 days,
  "fed a fire" count per winter, a brain-transplant test (his brain moved to a new island),
  and a "useless superstition" check on the skill library.
- **Honesty:** stages 1-2 are feasible on the laptop with numpy (not pure Python);
  stage 3-4 are feasible if the library and mechanism rules stay tiny; stages 5-6
  (building logic from reading, writing code) are long shots for a from-scratch brain on
  a CPU. Even 2026 language-model agents plateau around a quarter success on Minecraft
  redstone-circuit tasks (SciCrafter, unverified details).

---

## Part A: prior work (has anyone tried this?)

Short definitions used below: **RL** (reinforcement learning) = learning from rewards by
trial and error. **World model** = a part of the brain that predicts what will happen.
**From scratch** = no pretrained AI, no human example data. **LLM** = large language model
(a borrowed, pretrained brain like Claude or GPT).

### A1. From-scratch RL in survival/crafting worlds

| Work | What they did | What it means for Adam |
|---|---|---|
| **Crafter** (Hafner 2021) [1] | A 2D Minecraft-like survival world with 22 achievements (drink, eat, make tools, survive). Benchmark gives agents 1M steps. | Very close to Adam's world. Even good agents score low on the deep achievements. Adam's ~5M ticks per night is in the same range, but his brain is much simpler. |
| **Craftax** (Matthews et al., ICML 2024) [2] | Crafter rewritten to run ~250x faster on GPU, plus a much harder version (65 achievements). PPO gets ~90% on the easy version after 1 billion steps; the hard version stays largely unsolved (best ~18%, unverified figure from a later paper). | Survival-crafting with long chains is still hard for modern RL even with a billion steps. Expect Adam's progress to be slow and luck-dependent; compare over many islands. |
| **DreamerV3** (Hafner et al., Nature 2025) [3] | Learns a world model and "imagines" futures to learn what to do. First to collect diamonds in Minecraft with no human data or curriculum. Used milestone rewards along the way. | The strongest evidence that "learn a world model, then plan inside it" beats plain trial and error for long chains. Adam already has a small world model; using it to *plan* is the natural next step (Part B, stage 0 and 1). GPU-scale, though. |
| **EMERALD / Curious Replay** (2023-2025) [4][5] | World-model agents on Crafter. Curious Replay: replay the memories the model predicts worst. EMERALD (2025) passed human experts on Crafter at 10M steps. | Adam already replays surprising memories for his world model. Curious Replay supports doing it more systematically. |
| **VPT** (OpenAI 2022) [6] | Learned Minecraft from 70,000 hours of human video, then RL; made a diamond pickaxe in ~2.5% of episodes. | Shows how much borrowed human data it took. Not allowed for Adam; a contrast. |
| **MineDojo** (Fan et al. 2022) [7] | Minecraft benchmark plus a big internet knowledge base (YouTube, wiki) used to train a reward model. | Contrast: knowledge from the internet given up front. (Details from memory, unverified in this session.) |

### A2. Emergent tool use and open-endedness

| Work | What they did | What it means for Adam |
|---|---|---|
| **Hide-and-seek** (Baker et al., ICLR 2020) [8] | Two teams, only "hide/seek" reward. Six strategies emerged one after another (shelters from boxes, ramps, locking ramps). The competition created its own curriculum. Hundreds of millions of games on big compute. | Tool use emerged from pressure, not from being told. Their curiosity-only agents did much less. For Adam: a world that keeps pushing (winter, later rivals) matters more than more curiosity. The compute was far beyond a laptop. |
| **Go-Explore** (Ecoffet et al., Nature 2021) [9] | Remember promising states, *first return* to them, then explore from there. Solved hard-exploration Atari games. | Adam's place memory is a small version of this. Warm places + "return then experiment there" fits fire keeping. |
| **Avida** (Lenski et al., Nature 2003) [10] | Self-copying programs evolved the logic function EQU (needs at least 5 NANDs). It only evolved when simpler logic functions were also rewarded; some harmful mutations were stepping stones. | Directly relevant to stage 4-5: complex machines only appear if simpler parts are useful on their own. Water gates should help him drink or keep warm before they can become logic. |

### A3. Reading to act

| Work | What they did | What it means for Adam |
|---|---|---|
| **Learning to Win by Reading Manuals** (Branavan, Silver, Barzilay, JAIR 2012) [11] | Agent playing Civilization II learned *which manual sentence matters now* and how to use it, using only win/loss feedback. +34% over a no-text agent; won 65% against the built-in AI. | The closest ancestor of "read a claim, test it in the world". It shows text can help a learner without anyone labelling what the text means. It used a hand-built language parser and planning by simulation, far bigger than Adam. |
| **RTFM** (Zhong, Rocktäschel, Grefenstette, ICLR 2020) [12] | Grid world where each game has new rules written in a short document; the agent must read it to know which monster to fight. Generalised to unseen rules; needed a curriculum for multi-step reasoning. | Shows reading-to-act works when the text is about the agent's own world and the sentences are simple. Fits Adam's reading level 3 ("stone hit stone spark"). |
| **SPRING** (Wu et al., NeurIPS 2023) [13] | GPT-4 reads the Crafter paper and plays without training; beats RL agents trained 1M steps. | A contrast: reading works instantly when the brain already understands English. Adam has to earn that. |
| **Dynalang** (Lin et al., ICML 2024) [14] | World model that predicts future words as well as images and rewards; can pretrain on text alone. Handles game manuals and hints. | The best template for stage 2: words become one more thing his world model predicts. CPU cost is the problem at full size. |

### A4. Grounded language in embodied agents

| Work | What they did | What it means for Adam |
|---|---|---|
| **Hermann et al. 2017** [15] | 3D agent learned to follow multi-word instructions with no built-in language; word learning sped up as vocabulary grew; curricula helped. | Supports the teacher + word memory design. |
| **Grounded Language Learning Fast and Slow** (Hill et al., ICLR 2021) [16] | Agent with a special memory learned a new word from one exposure ("this is a dax") and used it right away. Memory also drove wanting to learn names. | Adam's word memory is this idea in miniature. Their result needed RL on GPU; the memory trick itself is cheap. |
| **BabyLM challenge** (2023-2025) [17] | Language models trained on ≤100M words (child-sized data). Clever architectures won; most "curriculum learning" submissions did **not** help reliably. | A warning for stage 2: "kids' stories first, then Wikipedia" is reasonable but not proven to help. Test it, don't assume it. |
| **TinyStories** (Eldan & Li 2023) [18] | Models under 10M numbers write fluent kids' stories when trained on simple GPT-written stories. | Possible on CPU at the small end, but the stories are GPT-written (knowledge given). |

### A5. LLM agent societies (for contrast)

| Work | What they did | What it means for Adam |
|---|---|---|
| **Generative Agents** (Park et al., UIST 2023) [19] | 25 GPT-driven characters in a town; memories, reflections, plans; a party spread by word of mouth. | Believable, but all knowledge is borrowed. Nova (sim/aibot.py) is this kind of bot. |
| **Project Sid** (Altera 2024) [20] | 10 to 1,000+ LLM agents in Minecraft formed roles, rules, taxes, spread a religion. | Shows what "civilisation" looks like with borrowed brains. Adam's path is the opposite: slow, earned. |
| **Voyager** (Wang et al. 2023) [21] | GPT-4 writes code skills into a growing skill library, building skills on skills. | Same shape as Adam's skill library, but the LLM writes the code. A preview of stage 6 if a borrowed brain were allowed. |
| **SIMA 2** (DeepMind, Nov 2025) [22] | Gemini-based agent in 3D games; self-improves on tasks and rewards Gemini invents, including in generated Genie 3 worlds. | The current frontier is "big pretrained model + self-play", not from scratch. |
| **Factorio Learning Environment** (2025) [23] | LLMs write programs to build factories. They found short tricks but failed at complex automation; weak spatial reasoning. | Even borrowed brains struggle to build multi-part machines. Calibrates stage 5. |
| **SciCrafter** (arXiv 2604.24697, Apr 2026) [24] | Minecraft redstone-circuit tasks testing the "discovery-to-application gap"; agents plateau around 26% success. (Only the search summary was available; unverified.) | The exact skill Dennis wants at stage 5 is hard even for today's best agents. |

### A6. Developmental / curiosity-driven AI

| Work | What they did | What it means for Adam |
|---|---|---|
| **Large-scale curiosity study** (Burda et al. 2018) and **RND** [25] | Curiosity-only agents went far in many games, but got stuck staring at random noise ("noisy TV"): random things are always surprising. | Adam's curiosity = surprise. Anything random in his world (rain, lightning, a fading word, later: infinite web pages) can trap him. |
| **Autotelic agents / IMGEP** (Colas, Karch, Sigaud, Oudeyer, JAIR 2022) [26] | Agents that set their own goals and prefer goals where they are *improving* ("learning progress") rather than just surprised. | Learning progress avoids the noisy TV: once something is random and stays unpredictable, there's no progress, so it stops being interesting. A clean upgrade for his curiosity head. |
| **Loss of plasticity** (Dohare et al., Nature 2024) [27] | Neural networks that keep learning for a long time slowly lose the ability to learn; fix: reset a tiny fraction of little-used units ("continual backprop"). | Adam learns for hundreds of sim years. Once he has a real neural network (stage 1), this becomes a real risk. |

### A7. Has anyone done the full combination?

No. The pieces map like this:

| Dennis's step | Closest prior work | Done from scratch on CPU? |
|---|---|---|
| Survive, discover fire/chemistry | Crafter/Craftax, DreamerV3 | From scratch yes, CPU no |
| World model that guesses before acting | DreamerV3, Dynalang | GPU |
| Words from a teacher, grounded | Hermann 2017, Hill 2021 | GPU |
| Read real text to act better | Branavan 2012, RTFM | Branavan ran on 2011-era machines; small but hand-built parser |
| Browse a library | World of Bits / MiniWoB, Humphreys 2022 [28][29] | Needed millions of human demos |
| Build logic/machines in own world | Avida (by evolution), SciCrafter (LLMs) | Avida yes (evolution, many organisms); learning agent no |
| Write code | Voyager (LLM) | No |

So Adam would be new. That is exciting, but it also means nobody can promise the later
stages work; each needs its own test.

---

## Part B: stage by stage

Format for each stage: **(a)** likely failure modes ("error assumptions"), **(b)** how to
test (pass/fail, threshold, islands; which existing check covers it), **(c)** what to add,
with source, rough CPU cost and where it fits. Everything in (c) is an ability, a sense, a
memory or a learning mechanism, never a scripted behaviour.

General testing rule (from HISTORY 42-43): **every test runs on at least 8 islands, the
same seeds for the before/after versions, and passes on 6 of 8 (75%)**, like `sim ready`.

### Stage 0: now (surviving winter: fire keeping, sea water, readiness checklist)

**How his brain works today (for context):** each of 7 heads is a straight-line score
(linear) over ~300 inputs, learned with SARSA(λ) (each step's guess is nudged toward
"reward now + next guess", with credit trailing back along recent steps; γ=0.95 per tick
means it mostly cares about the next ~20 ticks = 5 hours). Rewards are each need's change
per tick ×10. He can't see his need levels directly in the heads (they set the voting
weights instead). A tick is 15 minutes, a winter is 30 days = 2,880 ticks.

#### (a) Likely failure modes

1. **Perceptual aliasing (two different things look the same).** Confirmed in code:
   drinking sea water and lake water give identical inputs (water = only "river or not").
   Rivers are always fresh, so his only learnable rule is "flowing water is safe, still
   water is a coin flip". No credit-assignment fix can beat that. Same check needed for
   other pairs (wet vs dry grass looks, ripe vs rotten fruit age: does fruit look change as
   it rots?).
2. **Delayed credit assignment.** Sickness: +0.5 thirst reward at once, then -0.03 health
   per tick for 20 ticks. Fire feeding: a stick on a fire pays off over the next ~35 ticks
   and only if he stays. With λ·γ ≈ 0.86 per tick, credit from 20 ticks later shrinks to
   ~5%. The failed fix (γ 0.99, λ 0.97) made the credit wider for *everything*, so the
   steady winter drain and random sickness got smeared over hundreds of unrelated moves:
   more noise, not more signal. RUDDER's authors show why: TD learning fixes delayed errors
   only exponentially slowly in the delay, and long Monte-Carlo returns are very noisy [30].
3. **Rare conjunction / exploration collapse.** Feeding a fire needs (holding a dry stick)
   AND (standing next to a fire) AND (choosing put among ~100 options). He does ~1,000 puts
   per island but 0-1 sticks onto fires. Random exploration (2-10%) almost never lines these
   up, so the warmth head never gets the experience to learn from.
4. **Spurious correlations / superstitions.** Seen already: "combine → sharper" and "a fire
   starts ← move" (HISTORY 48). Any outcome that follows an action by chance (lightning,
   rain, a fire spreading) can get saved as a skill or a belief.
5. **Moving target in place memory.** Warm places are fires, and fires die. Place memory
   then points him to cold ash.
6. **Overfitting to one island / first days.** HISTORY 43: early luck shapes the brain.
   Place memory and world-model beliefs may be island-specific.
7. **Curiosity traps.** Surprise is rewarded; lightning, a flickering fire, or words that
   fade and come out wrong are "noisy TV" sources.
8. **Reward hacking (small).** E.g. farming the teacher's "yes" praise, or resting to dodge
   needs. Worth watching, not yet seen.

#### (b) Tests

| Check | Measure | Pass mark (suggested) | Covered today? |
|---|---|---|---|
| Survives a year | longest life | 120+ days on 6/8 islands | yes (`ready` year) |
| Salt-water sense | salt drinks per 30 days in the last 120 days | < 3 per 30 days, and falling | no; count from history/`firsts` or add a counter in bots.py `eat` |
| Fresh vs sea exam | exam rows `drink_fresh` and `drink_sea` | both within 15 points of reality | partly (exams), but **can't pass until water senses differ** |
| Fire keeping | sticks put onto a fire per winter; hours within 2 tiles of a burning fire on winter nights | 10+ feeds per winter; 50%+ of winter nights by a fire | no (fire_test.py measures hours by fires; add "feeds") |
| Superstition check | skills used 30+ times that worked < 10%; world-model beliefs ≥60% sure that the scratch-world exam says are < 10% | none | partly (exams); add to `sim book` or `ready` |
| Transplant test | copy his brain into a fresh body on an island he's never seen, run 120 days, count bad dreams vs a newborn brain and vs his home island | ≤ 1.5x his home-island bad dreams, and clearly better than newborn | no; new tool, cheap |
| Curiosity share | fraction of decisions where the curiosity head's vote was the biggest, in winter | < 30% when cold | no; diagnostic only |
| Steady | as now | as now | yes (`ready` steady) |

#### (c) What to add (ranked)

**Rank 1. Give water its own look and a taste (sense fix).** Cheapest, biggest expected gain.
- What: when water is a target, add its look (the `GROUND_LOOK` colour already used for the
  view, which differs a little between ocean, lake and river) and, on drinking, a taste
  number (how much brine is in it). Tasting is how animals do it; it's an ability.
  Optionally make the sea colour a bit more different so he *can* tell by looking.
- Why: no learning rule can separate two things that look identical. With the look in his
  inputs, the existing world model learns "drink this blue-green still water → sick"
  within a few tries, and the new "expect sick" input to his heads can use it.
- Where: `sim/bots.py` `_thing_features` (water branch; there are 10 feature slots, only 1
  used, so old saves still fit), the exams will then measure it. Needs Dennis's approval
  (it changes what he senses). CPU: nothing.
- Source/analogy: taste aversion in animals (Garcia, Ervin & Koelling 1966): rats link a
  *taste* to sickness even hours later, but they cannot link a light or sound to sickness.
  The trick is a sense that marks what was swallowed [31].

**Rank 2. "Aftermath memory": learn what an event is worth, and credit the event.**
- What: generalise the existing skill-`helps` tracking (`HELP_WINDOW`, `_track_skill`) to the
  world model's outcomes. When an outcome happens (felt sick, a fire appeared next to him,
  *new:* the fire next to him got more fuel, he ended up holding something warm), open a
  window of e.g. 48 ticks and add up each need's change in that window. Keep a running
  average per outcome: "after I got sick, health went down 0.6 on average"; "after a fire
  next to me got more fuel, warmth went up 0.4 in winter". These numbers come only from his
  experience.
- How it's used (two options, try in this order):
  - (i) **Decision-time lookahead.** He already computes `expect` = what his world model
    predicts each action will do. Add `Σ P(outcome | action) × worth(outcome)` per head to
    the vote. That is one step of model-based planning (like Dyna/Dreamer, tiny) [3][32].
  - (ii) **Potential-based shaping.** At the tick the event happens, give the head an extra
    reward equal to the *predicted* aftermath, and take it back gradually as the real
    aftermath arrives (shaping of the form γΦ(s')-Φ(s)). Ng, Harada & Russell (1999) proved
    this kind of shaping does not change what the best behaviour is, so it can't teach him
    a wrong goal [33]. This is the same idea as RUDDER's "move the reward to the moment
    that caused it" [30], without RUDDER's big network.
- New noticing ability needed: "the fire next to me got more fuel / burns longer" as an
  outcome in `worldmodel.outcome()` (the fire's fuel is already a sense: `_thing_features`
  returns `[world.fires[i]]`). Without it, putting a stick on a fire looks like nothing
  happened, so no amount of credit machinery will link it to warmth.
- Why this differs from what failed: it doesn't stretch credit over everything; it attaches
  long-window credit only to *specific noticed events*, the way taste aversion works.
- Where: `sim/learning.py` (`feedback`, `_with_expectation`, a small dict of outcome
  worths saved in `to_dict`), `sim/worldmodel.py` (one new outcome; appending it at the end of
  `OUTCOMES` isn't enough on its own, because the yes/no outcomes come first (`BINARY = 10`)
  and a new yes/no outcome shifts the amounts after it, so old saves need a small migration). CPU: tiny (a few dozen numbers, one window list).
- Risk: an event that merely *coincides* with good times (e.g. "heard a word" in summer)
  gets a worth it doesn't deserve. Mitigate by comparing with the average need change in
  windows *without* the event (a baseline), and only using outcomes the world model can
  already predict from his action.

**Rank 3. Replay for the heads (Dyna-lite), prioritised by surprise and big need changes.**
- What: keep a small buffer (a few hundred) of decision steps (features, rewards, next
  features), favouring those with big rewards or big surprises (salt-water sickness,
  first warmth by a fire). While resting, replay a few through `_learn`, as he already does
  for the world model. Prioritised replay [34] / Curious Replay [5].
- Why: the fire-feeding and sickness experiences are rare; one lucky stick-on-fire event is
  currently learned from once and then fades. Replay multiplies rare lessons.
- Where: `sim/learning.py`; mirror `WorldModel.replay`. CPU: small (a few extra dot products
  per rest tick).
- Risk: replaying with old "next step" values is slightly off-policy; keep the buffer
  short and replay 1-3 per tick.

**Other options (lower rank):**
- **Successor features** (Barreto et al. 2017) [35]: learn "how often will each outcome
  happen from here on" per action, and separately "what each outcome is worth to each
  feeling". This is the principled, multi-step version of rank 2 and fits the
  one-head-per-feeling design (the outcome counts are shared; only the worths differ per
  head). Cost: ~15 outcome predictors × ~300 inputs = ~4,500 more numbers; maybe 20-30%
  slower. Try if rank 2 works but only one step ahead isn't enough.
- **Options / longer skills** (Sutton, Precup & Singh 1999) [36]: let a skill have "keep
  repeating while it keeps working" (an option with its own stop condition) so "stay by the
  fire and keep putting things on it" can become one choice. This must be learned from his
  own successes (the skill library already saves steps); a hand-written "tend fire" option
  would be scripting. Medium cost, medium risk.
- **Remember things, not only places:** extend place memory with "the kind of thing that
  made it better" (fire, sticks) so a dead fire's place doesn't fool him (Go-Explore-style
  return to promising states [9]).
- **Hindsight credit assignment** (Harutyunyan et al. 2019) [37]: blame past actions by how
  likely they made the outcome. Elegant, but needs an extra learned model of his own
  choices; long shot for now.
- **Learning-progress curiosity** [26]: reward getting *better* at predicting, not surprise
  itself. Protects against noisy TV; small change in `feedback`.
- **What not to repeat:** longer γ/λ for all heads (failed, HISTORY 49). Also be careful with
  longer `HELP_WINDOW` alone; it has the same noise problem unless compared to a baseline.

Wait for the result of the running "expect features" test first: rank 2(i) builds directly
on it.

### Stage 1: a bigger brain (real neural network, still his own, CPU)

#### (a) Failure modes
- **Losing what he knows on the swap.** A new network starts empty; if it simply replaces
  the linear heads, he relearns from zero and his bad-dream count jumps.
- **Catastrophic forgetting** (new lessons overwrite old ones, e.g. learning winter undoes
  summer drinking) and **loss of plasticity** over hundreds of sim years [27].
- **Instability:** neural nets with TD learning can blow up (values running away), the
  "deadly triad" (Sutton & Barto, ch. 11) [38].
- **Speed:** pure-Python matrix maths is far too slow; ticks/sec could fall 10x.
- **Bigger ≠ smarter if the senses are the bottleneck** (stage 0 finding).

#### (b) Tests
- **Same-seed A/B on 8 islands, 625 days:** new brain must not be worse on bad dreams,
  exam score or `ready` checks (no check may go from pass to fail).
- **Speed check:** ≥ 100 ticks/sec on the Zenbook (≈ 3M ticks per 8-hour night).
- **Forgetting check:** exam rows learned early (drinking, knapping) keep their score
  within 10 points over 2 sim years.
- **Plasticity check:** share of hidden units that never activate < 20%; a "new rule"
  probe (change one scratch-world rule; does he adapt within N tries?).
- **Stability:** no head value larger than e.g. 100 (log a warning).

#### (c) What to add
- **numpy, small network, same `decide`/`feedback` methods.** One shared hidden layer
  (64-256 units) feeding the 7 heads, all candidates scored in one matrix multiply. Rough
  cost: 150 candidates × 400 inputs × 128 units ≈ 8M multiply-adds per tick, about
  1-3 ms in numpy, so a few hundred ticks/sec is plausible (estimate, not measured). This
  is the first break from pure Python; Dennis's decision.
- **Teach the new brain from the old one** (distillation / "kickstarting", Schmitt et al.
  2018 [39]): for a few sim days the new network learns to copy the old heads' scores
  while also learning from rewards. It's still his own brain teaching itself.
- **Replay buffer + target network** (copy of the network updated slowly) for stability
  (DQN, Mnih et al. 2015 [40]).
- **Continual backprop** (reset a tiny share of unused units) against plasticity loss [27].
- **Optional memory (a small recurrent unit)** so he can carry "I drank from that water
  a while ago" internally. Costlier; only after the above works.
- Don't jump to DreamerV3-size models: they need a GPU.

### Stage 2: reading real text (reading levels, Faraday, kids' stories, Simple Wikipedia)

#### (a) Failure modes
- **Parroting:** a next-word predictor can produce fluent sentences with no link to his
  world ("stone hit stone spark" as a sound pattern only).
- **Grounding failure:** book words that never link to things he has sensed ("candle",
  "oxygen", "gas" don't exist in his world, or exist under different rules).
- **Believing the book over his own eyes:** his world's rules differ from Earth on purpose.
  Faraday describes Earth chemistry; if text predictions override experience, his physics
  exam scores could *drop*.
- **Old/OCR English:** 1860s phrasing and OCR mistakes (~100 fixed, some will remain).
- **Given knowledge creeping in:** TinyStories and Wikipedia carry modern-world facts.
- **Curriculum doesn't help by itself** (BabyLM finding) [17].
- **CPU wall:** even a 1-10M-number language model takes nights to weeks on a CPU.

#### (b) Tests
- **Sentence-to-picture test (level 3 already does this):** pass when he predicts the
  outcome from the sentence alone at ≥ 75% across 8 islands, on sentences *made from his own
  world's rules* that he has never seen.
- **False-claim test:** show sentences that are false in his world ("wet grass catches
  fire"). Pass = after testing, his world model keeps the true prediction (exam score on
  that row doesn't drop) and he tries the experiment (a "read → try" event in the log).
- **Word-to-thing test:** given a learned word, does his word memory pick the right thing
  out of 4 by senses alone? ≥ 90% for learned words. Covered partly by the teacher's
  "learned" count.
- **Cloze test on held-out text:** fill in a missing word in Faraday paragraphs he hasn't
  read; compare with a frequency-only baseline. Only meaningful at level 4.
- **Exam guard:** physics exam average must not fall more than 5 points after reading starts.

#### (c) What to add
- **Words as world-model outputs** (Dynalang [14]): the world model also predicts the next
  word he will hear/read, and words are inputs to it. Small version: keep the linear model,
  add a word-prediction head over his small vocabulary. Cheap.
- **Cross-situational word learning + one-shot memory** (Yu & Smith 2007 [41]; Hill 2021
  [16]): already the design of `WordMemory`; keep it, it's cheap.
- **Branavan-style relevance:** let him learn *which sentence of the page he is holding*
  helps right now from outcomes alone [11]: a score per sentence that rises when acting
  after reading it went well. Fits `sim/books.py` pictures → sentences.
- **Text model on CPU (later):** a tiny word-level model (≤ 2M numbers, numpy or PyTorch)
  on: (1) sentences generated from *his own world's rules and words*, (2) Faraday, and
  (3) optionally a curated, filtered slice of Simple Wikipedia. Measure whether the order
  helps (BabyLM says often not). TinyStories only if Dennis accepts GPT-written text.
- Keep "world beats book": book-based predictions update with a lower learning rate than
  direct experience.

### Stage 3: curated library + browsing abilities

#### (a) Failure modes
- **Sparse reward / no reason to read:** browsing doesn't change hunger or warmth, so the
  heads ignore it unless curiosity pays.
- **Noisy-TV trap:** every page is new; novelty curiosity could make him click forever [25].
- **Action-space explosion:** many links × scroll positions; random clicking rarely
  reaches the useful page. MiniWoB/World of Bits agents needed behavioural cloning;
  Humphreys et al. used 2.4 million human demonstrations to reach human level [28][29].
- **Reading without retention:** he passes over pages but nothing changes in his world model.
- **Library leaks:** pages mentioning the modern world, people, news.

#### (b) Tests
- **Find-a-page test:** given a word he knows, reach the page about it from the index
  within 10 actions; ≥ 70% over 20 tries.
- **Read-then-do test:** after reading a page with a claim about his world (from stage 4
  rules), does he try it within 3 sim days? Does the world-model prediction change toward
  the truth after reading? (log "read claim → tested → kept/rejected").
- **Click-loop check:** share of time in the library when needs are urgent < 10%.
- **Leak check:** a script that scans the curated folder for banned words/dates/names
  before Dennis approves a page.

#### (c) What to add
- Keep the library tiny at first (10-30 short pages) and the actions few (open, read,
  scroll, follow link, back, search), as Dennis planned.
- **Learning-progress curiosity** instead of novelty for pages [26]: a page is interesting
  if it *improved* his predictions, not just because it is new.
- **Link reading to the world model** (the science loop): a sentence becomes a predicted
  outcome; testing it in the world is the reward signal (Branavan [11], RTFM [12]).
- Browsing as goals he sets himself (autotelic, IMGEP [26]): "find the page whose words
  predict this outcome I can't explain".
- Cost: small if text-only; the text model from stage 2 is the expensive part.

### Stage 4: mechanism world rules + place/connect actions

#### (a) Failure modes
- **Hand-placed invention by the back door:** rules shaped exactly like the answer ("an
  AND-gate block") break "discovery, not given".
- **Exploits (reward hacking by physics):** a rule bug that gives free warmth or water
  (a perpetual water wheel) gets found and farmed.
- **Too many combinations:** place × connect × materials; random building almost never
  makes a working mechanism.
- **Speed:** water/flow simulation on more tiles slows the tick loop.
- **No reason to build:** if mechanisms don't help needs, he never builds (Avida lesson).

#### (b) Tests
- **Reachability tests** like `tests/test_chemistry.py`: prove with the rules alone that a
  water-AND, OR, NOT, a latch (memory) and a 2-bit counter can be built. Pass = all
  buildable; no rule mentions "gate".
- **Exploit hunt:** a random/fuzz agent builds random structures for many ticks; flag any
  structure that raises a need with no input (energy/water from nothing).
- **Speed budget:** ticks/sec drops by < 20% with 200 placed parts.
- **Usefulness check:** at least one simple mechanism helps a need (e.g. a channel brings
  fresh water nearer, a shelter keeps heat). This is what gives stepping stones.

#### (c) What to add
- **Stepping stones that pay on their own** (Avida [10]; hide-and-seek pressure [8]):
  channels for drinking/irrigation, windbreaks/shelters for winter, levers to move heavy
  stones. Logic should be a side effect of tools he already wants.
- **Mechanism outcomes as things he can notice** (water started/stopped flowing there,
  something tipped, a spark went along metal) so the world model can learn them.
- **place/connect as two basic actions** only, as planned.
- Cost: keep updates local (only tiles near changed parts) to protect speed.

### Stage 5: building machines from what he read (gates → counters → simple machine)

#### (a) Failure modes
- **Copying surface instead of idea:** the text talks about wires/tape; his world has
  channels/stones. Without mapping, nothing transfers.
- **Credit over long builds:** a 10-part machine works only when all parts are right;
  failure tells him little about which part is wrong.
- **Can't predict his own machine:** a one-step world model can't simulate a chain of parts.
- **Never composes:** skills currently nest only one level ("one level for now").
- **Long shot:** even LLM agents plateau ~26% on Minecraft redstone tasks (SciCrafter,
  unverified) [24]; Factorio agents failed complex automation [23].

#### (b) Tests (all judged by the world rules, as Dennis planned)
- **Truth-table test:** for a structure he built, he predicts the output for every input
  combination *before* running it; pass = all predictions right and the structure works,
  on 3 of 4 islands.
- **Transfer test:** after building a gate in water, build it with a different material
  (tipping stones/metal sparks).
- **Repair test:** break one part; does he find and fix it within N tries?
- **Adder test (milestone):** a machine that adds two 1-bit numbers, then 2-bit.

#### (c) What to add
- **Deeper skill nesting** (skills from skills, more than one level), learned from his own
  successes (Voyager-style library, but his own [21]).
- **Multi-step planning with his world model** (Dreamer idea [3]): chain predictions part
  by part. Feasible only for small machines on CPU.
- **Self-set goals** (autotelic [26]): "make water reach that tile when both gates are open".
- **Debugging ability:** a sense of "where in the machine the flow stopped" (an ability,
  not an answer) to make failures informative.
- Be honest with Dennis: gates and a latch are realistic; a counter is a stretch; a
  Turing machine in the abstract is a very long shot for this brain on this laptop.

### Stage 6: writing real code via the moderator queue

#### (a) Failure modes
- **Specification gaming:** code that technically passes but changes the rules in his
  favour (free food, removes winter, edits his own rewards: "reward tampering").
- **Unreadable or huge submissions** that Dennis can't review; flooding the queue.
- **Escaping the sandbox** (file access, network) if code runs before approval.
- **Program synthesis from scratch is extremely hard:** every code-writing agent in the
  literature uses a pretrained LLM (Voyager, FLE).

#### (b) Tests
- Every submission must come with (1) his prediction of what it will do and (2) a scratch-world
  run showing it (like exams). Dennis approves only if both match.
- **Guard tests:** code can't touch rewards, needs, his own brain file, the canon event, or
  anything outside the world; static check + scratch run under a no-network, no-file user.
- **Rate limit:** e.g. max 3 submissions per real week.

#### (c) What to add
- **A small "world-rule language" instead of Python:** his code is a list of his own world's
  building blocks (when X near Y, then Z), which the moderator queue turns into rules. Much
  more reachable for his brain than Python, and much safer to review.
- Python only if he later has real language (very long shot).

### Briefly: a partner / second bot after readiness

- **Failure modes:** a non-learning partner adds noise (HISTORY 42: 4x bad dreams on one
  island, neutral over 8); a learning partner may compete for the same fire/food; emergent
  language needs both to learn and a shared goal (notes/talking-research.md).
- **Tests:** 8-island comparison with/without partner; shared-goal tasks (two people needed
  to carry a heavy stone/keep a fire overnight); words used by both for the same thing.
- **Add:** the bond ability (already planned), a joint task that one bot alone can't do,
  and the same readiness checks run on both.

---

## Sources

1. Crafter (Hafner 2021): https://arxiv.org/abs/2109.06780 ; scoreboard https://pypi.org/project/crafter
2. Craftax (Matthews et al., ICML 2024): https://proceedings.mlr.press/v235/matthews24a.html ; later status (18%, unverified): https://arxiv.org/html/2511.04904v1
3. DreamerV3 (Hafner et al., Nature 2025): https://ideas.repec.org/a/nat/nature/v640y2025i8059d10.1038_s41586-025-08744-2.html ; https://arxiv.org/abs/2301.04104
4. EMERALD (ICML 2025): https://arxiv.org/abs/2507.04075
5. Curious Replay (Kauvar et al., ICML 2023): https://proceedings.mlr.press/v202/kauvar23a.html
6. VPT (OpenAI 2022): https://openai.com/index/vpt
7. MineDojo (Fan et al., NeurIPS 2022): https://arxiv.org/abs/2206.08853 (not re-checked in this session)
8. Hide-and-seek (Baker et al., ICLR 2020): https://arxiv.org/abs/1909.07528 ; https://openai.com/index/emergent-tool-use
9. Go-Explore (Ecoffet et al., Nature 2021): https://www.nature.com/articles/s41586-020-03157-9
10. Avida, evolution of complex features (Lenski et al., Nature 2003): https://www.nature.com/articles/nature01568
11. Learning to Win by Reading Manuals (Branavan et al., JAIR 2012): https://jair.org/index.php/jair/article/view/10760
12. RTFM (Zhong et al., ICLR 2020): https://arxiv.org/abs/1910.08210
13. SPRING (Wu et al., NeurIPS 2023): https://arxiv.org/abs/2305.15486
14. Dynalang (Lin et al., ICML 2024): https://proceedings.mlr.press/v235/lin24g.html
15. Grounded language learning in a simulated 3D world (Hermann et al. 2017): https://arxiv.org/abs/1706.06551
16. Grounded Language Learning Fast and Slow (Hill et al., ICLR 2021): https://arxiv.org/abs/2009.01719
17. BabyLM findings: https://arxiv.org/abs/2504.08165 ; 2024 findings https://arxiv.org/abs/2412.05149 ; 2025 workshop https://aclanthology.org/2025.babylm-main
18. TinyStories (Eldan & Li 2023): https://arxiv.org/abs/2305.07759
19. Generative Agents (Park et al., UIST 2023): https://arxiv.org/abs/2304.03442
20. Project Sid (Altera 2024): https://arxiv.org/abs/2411.00114
21. Voyager (Wang et al. 2023): https://arxiv.org/abs/2305.16291
22. SIMA 2 (DeepMind, Nov 2025): https://deepmind.google/blog/sima-2-an-agent-that-plays-reasons-and-learns-with-you-in-virtual-3d-worlds/ ; https://arxiv.org/abs/2512.04797
23. Factorio Learning Environment (Hopkins et al., NeurIPS 2025 D&B): https://arxiv.org/abs/2503.09617
24. SciCrafter, "Can Current Agents Close the Discovery-to-Application Gap?" (Apr 2026): https://arxiv.org/abs/2604.24697 (only the search summary seen; unverified)
25. Large-Scale Study of Curiosity-Driven Learning (Burda et al. 2018): https://arxiv.org/abs/1808.04355 ; RND: https://openai.com/index/reinforcement-learning-with-prediction-based-rewards
26. Autotelic agents survey (Colas, Karch, Sigaud, Oudeyer, JAIR 2022): https://jair.org/index.php/jair/article/view/13554
27. Loss of plasticity in deep continual learning (Dohare et al., Nature 2024): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11338828/
28. World of Bits / MiniWoB (Shi et al., ICML 2017): https://proceedings.mlr.press/v70/shi17a.html
29. A data-driven approach for learning to control computers (Humphreys et al., ICML 2022): https://proceedings.mlr.press/v162/humphreys22a.html
30. RUDDER: Return Decomposition for Delayed Rewards (Arjona-Medina et al., NeurIPS 2019): https://arxiv.org/abs/1806.07857
31. Taste aversion / long-delay learning (Garcia, Ervin & Koelling 1966; review): https://www.americanscientist.org/node/3670 ; https://psychology.hanover.edu/classes/Learning/papers/Kalat%20Rozin%201973.pdf
32. Dyna (Sutton 1991, "Dyna, an integrated architecture for learning, planning, and reacting"): https://dl.acm.org/doi/10.1145/122344.122377 (from memory, not re-checked)
33. Policy invariance under reward transformations / potential-based shaping (Ng, Harada, Russell, ICML 1999): https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf (from memory, not re-checked)
34. Prioritized Experience Replay (Schaul et al. 2016): https://arxiv.org/abs/1511.05952 (from memory)
35. Successor Features for Transfer in RL (Barreto et al., NIPS 2017): https://arxiv.org/abs/1606.05312
36. Options framework (Sutton, Precup & Singh 1999, "Between MDPs and semi-MDPs"): https://doi.org/10.1016/S0004-3702(99)00052-1 (from memory)
37. Hindsight Credit Assignment (Harutyunyan et al., NeurIPS 2019): https://arxiv.org/abs/1912.02503
38. Sutton & Barto, Reinforcement Learning: An Introduction (2nd ed.), ch. 11 "deadly triad": http://incompleteideas.net/book/the-book-2nd.html
39. Kickstarting deep RL (Schmitt et al. 2018): https://arxiv.org/abs/1803.03835 (from memory)
40. DQN (Mnih et al., Nature 2015): https://www.nature.com/articles/nature14236
41. Cross-situational word learning (Yu & Smith 2007): https://doi.org/10.1111/j.1467-9280.2007.01915.x (from memory)
42. Hybrid Reward Architecture (van Seijen et al. 2017), the basis of Adam's heads: https://arxiv.org/abs/1706.04208

Not verified in this session (marked above): Craftax 18% figure, MineDojo details, SciCrafter
details (arxiv.org could not be opened directly), and the "from memory" links (32-34, 36,
39, 41), which are standard references whose URLs were not re-checked. CPU speed estimates
for stage 1-2 are rough calculations, not measurements.
