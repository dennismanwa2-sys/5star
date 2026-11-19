# How other projects let bots reproduce and interact (research, Nov 18 2026)

Collected by a research agent. Several primary sources (arxiv, openai.com) were
blocked from the research session, so some details come from summaries; anything
not confirmed is marked "unverified".

## What others did

- **Sugarscape (1996)**:
  - **Reproduction:** two neighbours of opposite sex can have a child if both are
    fertile (right age and enough sugar) and there's an empty cell next to one of them.
  - **Cost:** each parent gives half its starting sugar to the child.
  - **Inheritance:** the child gets each trait from one parent or the other, Mendel-style.
  - **Culture:** neighbours copy one random "culture bit" from each other, which
    produces tribes.
  - **Trade:** swaps happen only if both sides gain. Prices settle with no market.
  - Exact fertility ages are unverified.
- **Polyworld (1994)**:
  - **Mating:** two bots touching must both switch on their "mate" output at the same
    moment, a built-in kind of mutual consent.
  - **Cost:** each parent gives part of its energy to the child (how much is in its genes).
  - **Inheritance:** genes only (wiring plus mutation). Learned brain changes are
    probably not passed on (unverified).
  - **What emerged:** predators and prey, cannibalism, mimicry.
- **Tierra / Avida**: programs copy themselves. Parasites that used other programs'
  copy code evolved on their own.
- **Neural MMO (2019)**: many learning agents forage and fight. No reproduction.
- **Smallville / Generative Agents (2023)** and **Project Sid (2024)**:
  - These run on borrowed AI brains. Nobody reproduces.
  - Interaction is talking. In Smallville, news of a party spread from 1 agent to
    about 12–13, and friendships grew.
- **Emergent language (Lazaridou 2017; Mordatch & Abbeel 2017)**:
  - Learning agents with a shared goal invent their own symbols.
  - With symbols switched off, they point and guide instead.
- **Learning by imitation (DeepMind, Nature Comms 2023)**: a learning agent copied an
  expert in real time and kept the skill after the expert left.
- **Passing on a learned brain**:
  - **Lamarckian:** copy the learned numbers to the child. Ackley & Littman (1994)
    found this got results faster.
  - **Baldwinian:** pass genes only, so the child must relearn. Hinton & Nowlan (1987)
    showed that learning still speeds up evolution.

## Options for this sim (all "ability, not reason")

1. **Mutual-choice mating**:
   - Add a basic action `mate`. It only works if two adults are next to each other,
     both choose it in the same tick, both have enough food and energy, and there's
     space for the child.
   - Each parent pays energy, and the child gets mixed traits with small random changes.
   - No rule says *when* to mate, so booms and crashes come from food supply.
   - Catch: bots need some urge (a feeling) or they never use the action.
2. **Copying skills by watching (no understanding)**:
   - A rule-based bot near someone who did a chain of steps and then felt better can
     copy the steps into its own skill library, sometimes wrongly.
   - Children copy most, because they're near their parents.
   - This matches CLAUDE.md's plan for rule-based bots.
3. **Passing on Adam's brain**: a full copy (Lamarckian, fast) or traits only
   (Baldwinian, the child relearns). This is the open keep-vs-share decision. Make a
   full copy a moderator-approved option.
4. **Culture tags and trade**:
   - Culture bits drift toward the neighbours'.
   - A `give` action works only if both sides end up better off.
   - Groups can form without any "tribe" rule. In Sugarscape the tags tended to merge
     into one culture over time.

Invented language (option from the emergent-language work) only fits Adam's learning
brain. Rule-based bots could copy symbols but not invent meanings.
