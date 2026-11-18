# How Adam could learn to talk (research, Nov 18 2026)

Collected by a research agent. arxiv/huggingface were blocked for that session, so some
details come from abstracts and summaries; anything not confirmed is marked "unverified".

## What the research says

### Bots inventing their own language
Sources: Lazaridou 2017, Mordatch & Abbeel 2018, Havrylov & Titov 2017, Kottur 2017, survey 2020.

- **How it works in the experiments:** a speaker and a listener share a goal, like
  "pick the right object" or "go to the food". The speaker can only send meaningless
  symbols, and over time the symbols come to mean things.
- **With grammar:** Mordatch & Abbeel got a basic language with grammar. With symbols
  switched off, their agents pointed and guided instead.
- **The problem:** most invented languages work but aren't readable by humans and
  don't have grammar (Kottur 2017). We'd have to decode them.
- **Every setup needs a speaker, a listener and a shared goal.** A bot alone has no reason
  to make symbols. Self-talk needs special extra machinery (VQEL 2025). **Adam alone won't
  invent a language.**

### Learning words like a child (grounding)
- **Fast word learning:** DeepMind agents learned words by doing what written instructions
  said; word learning sped up as they knew more words (Hermann 2017). With a memory
  module, an agent learned a brand-new word from one example (Hill 2020).
- **BabyAI (2019):** learning from a teacher took about 100,000 to 1,000,000 examples,
  too many for a human to give by hand.
- **Cross-situational learning** (Yu & Smith 2007/2008): people and babies learn words from
  many ambiguous moments by counting which word keeps showing up with which thing.
  This is simple and cheap.
- **Dynalang (ICML 2024):** the brain's predictor also predicts the next word, so words
  join the things it predicts. This fits Adam's world model directly.

### Learning English from text (TinyStories plan)
- **The dataset:** 2.1M simple stories using words a 3–4-year-old knows, about 2–3 GB.
  Very small models (1–10M numbers) wrote fluent little stories. Caveat: GPT wrote the
  stories, so the knowledge is "given" even though the brain is his own.
- **Training cost:** Karpathy's llama2.c trained small models on 4 big GPUs in hours.
  Community reports: about 9 hours for a 30M model, but on a GPU or Mac GPU, not a CPU.
- **On a CPU-only laptop:**
  - Pure Python is far too slow beyond toys. Karpathy's microgpt trains on 32K names
    in about a minute and nothing bigger.
  - Realistic options are numpy (minimum) or PyTorch (best). That would be the first
    break from the plain-Python-only rule.
  - Estimate (unverified): a 1–3M model on PyTorch CPU takes one to a few nights.

### Speech (voice)
Learning real speech from audio needs pretrained speech parts and lots of GPU time.
That's not realistic on this laptop. **Text symbols are the route.** A voice could be added
later as text-to-speech output, which would be a borrowed part.

## Options for Adam

| Option | Needs | Laptop cost | Result | Fits "discovery, not given"? |
|---|---|---|---|---|
| a) Invent a language with a partner | a second LEARNING bot, a symbol action, a reason to cooperate | small | a private code of a few dozen symbols, probably unreadable | excellent |
| b) Dennis as teacher | a text box where Dennis types words while Adam sees things | tiny (but Dennis's time) | 20–100 grounded words ("water", "fire", "cold"), one-word speech | good: only the names are given |
| c) His own TinyStories brain | numpy/PyTorch, the dataset | one to a few nights | fluent toddler-story English, not linked to his world at first | weaker: GPT-written text |
| d) Hybrid, staged | all of the above, in order | grows over time | grounded words first, English later | strongest |

Recommended (d), in order:
1. A symbol action, used with a partner bot and/or Dennis.
2. Dennis names things; words become things his world model predicts (Dynalang style).
3. Once he has hundreds of grounded words, train on TinyStories with a numpy/PyTorch
   brain, starting from those words. Experience comes first, like a child, and the
   text teaches him later.

Note: rule-based bots can't be language partners because they don't learn.
