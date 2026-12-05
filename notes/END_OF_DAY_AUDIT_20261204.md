# End-of-day T1–T5 audit — December 4, 2026

Dennis moved the review from Claude Opus to GPT because Opus used more credits
than expected. Base main was `30514ec`; Gemini work was `a5387f1`. This audit
integrates the approved game work and safe clone tooling, while rejecting the
unflagged production instinct changes on empirical regression evidence.

## T1: failure reproduced; fixes require a fresh qualification run

The completed two-hour run in `saves/task1-20261204` is immutable failed evidence.
All 12 original artifacts were archived and hash-verified before integration at
`C:\Users\denni\5star-backups\gpt-endofday-20261204\task1-evidence`.
No new two-hour run was started, no checkpoint repaired in place, and no model
promoted. Historical reports must be audited with their historical source;
changed-source diagnostics do not recertify them.

The 455 held-out labels cover 708 vocabulary IDs including forms. Their mean
output bias change was -0.99909, versus -0.07400 elsewhere; held-out seen counts
increased by zero, versus 665.81 on average elsewhere. Validation target losses:

| Targets | Starting checkpoint | Failed candidate |
|---|---:|---:|
| Overall | 3.07580 | 3.36814 |
| Held-out | 4.19330 | 16.04770 |
| Other | 3.04275 | 2.99307 |

Held-out targets represent 2.873% of this validation sample. Training now masks
all held-out output forms before softmax and preserves their W2/b2 parameters
and any existing Adam moments. Training-context/target filters remain in force;
inference still includes the full vocabulary. Tests exercise stale optimizer
momentum, normalized masked probabilities, active-row learning, and rejected
forbidden targets. Holdouts, definitions, gate thresholds and evaluation seeds
were not weakened.

Before and after the failed run, full puzzle solves were 0/12 at every tier.
Slot accuracy changed T1 .125→.09025, T2 .10283→.03058, T3 .12850→.05508.
Tier-1 answer recall at top 1/5/12 was .163/.367/.551 initially,
.082/.429/.571 for the failed candidate, .163/.388/.510 after restoring held-out
output rows IN MEMORY, and .184/.469/.612 with the head additionally disabled.
Those ablations were diagnostics only; no modified checkpoint was saved.

Direct concept retrieval across all 421 train/455 held-out definitions gives
candidate train top-1/5/12 .342/.534/.622 versus held-out .068/.207/.281.
Restoring output rows improves held-out retrieval to .088/.235/.297; disabling
the head then yields .073/.182/.262. This supports a substantial generalization
gap, alongside output damage. It does not justify selecting a head setting on
held-out results or claiming that masking alone will meet the 75% puzzle gate.

The decoder now ranks each public clue once, propagates crossing constraints,
tracks assigned slots independently of filled cells, and searches by admissible
score bounds with depth tie-breaking. This fixes order-dependent scoring and
root-branch budget starvation. It remains bounded to 120 candidates per slot
and 4,000 search nodes; incomplete search does not prove unsatisfiability. No
parameters were tuned against new held-out puzzle outcomes.

## T2: proposed production instincts rejected

Frozen-source 120-day regressions used seeds 11/13/29/37 and all three modes.
The table gives mean dreams / physics / biology / claim accuracy:

| Source/mode | Dreams | Physics | Biology | Claims |
|---|---:|---:|---:|---:|
| 30514ec baseline | 16.75 | 69.25 | 61.50 | .709 |
| a5387f1 baseline | 16.50 | 70.25 | 62.00 | .709 |
| 30514ec book experiments | 18.00 | 70.00 | 60.75 | .667 |
| a5387f1 book experiments | 17.50 | 65.75 | 64.50 | .709 |
| 30514ec random curiosity | 17.00 | 70.00 | 60.50 | .709 |
| a5387f1 random curiosity | 16.25 | 68.00 | 63.50 | .792 |

Physics drops in two modes fail the stated no-regression rule. Therefore
`sim/learning.py` remains byte-for-byte at 30514ec. The rejected patch and complete
paired regression evidence remain in the backup directory; gemini/work is
untouched. Tests for rejected instincts were replaced by a guard that they are
absent, rather than enabling unsafe behavior to make their tests pass. The
current baseline's .667 book claim accuracy also fails the >=.875 Goal 1 gate;
an earlier historical .875 result is not current qualification evidence.

Clone teacher bodies use true terrain/water/poison information in BOTH arms.
That privilege is explicitly disclosed and never passed to Adam. These are
assisted-clone trials, not an unassisted-survival benchmark. Teaching retains
all five needs, fear, sickness and latched-stop checks. Controlled heat trials
now execute the same native action in both arms and differ only in initial item
temperature; both predictions precede either exposure. No recipes, physical
actions for Adam, or success counters are injected.

Personal chemistry attribution now records actual native held-item
transformations even when another actor or the ground made the global first.
It preserves legacy evidence and does not invent unrecorded earlier reactions.
Only history/readiness accounting changed. Four seeds with a real charcoal
transformation plus 300 native engine ticks each were exact in world/brain/RNG
state after removing the new history entries. Physics and recipes are unchanged.

Vision eligibility now independently requires all six Goal 2 measurements,
all seven readiness checks, >=.875 claim accuracy, 240 days, intact source hashes,
six false flags, no origin disclosure, enabled controlled trials, positive pair
count, and zero predictor-input aliases. Stale stored eligibility is not trusted.

## T3/T4/T5: game integration and fair-play verification

Integrated campaign: Solitaire 40/60 wins, Chess 20/40, Spider 0/20.
All 120 traces replayed with exact public views, legal moves and win claims:
15,004 Solitaire moves, 574 Chess moves, 10,000 Spider moves. Private replay keys
were written after player exit and remain outside tracked source.
Solitaire promoted to the hard certified tier; the campaign does not establish
hard/random mastery. Chess remained at generated puzzles and does not establish
full-game strength. Spider rules/curriculum infrastructure does not establish
learned mastery. Existing deterministic planner/transfer checks remain part of
the full suite; no exploration retuning was justified by a confirmed defect.
The unreachable learner branch was removed. Chess 1.11.2 stays in isolated deps;
no global install was needed.

Fresh independent review round 1 found one P2: Spider-only replay required the
optional Chess package. Lazy per-game referee imports and a Chess-blocked replay
test fix it. A second fresh review of the entire integrated diff found zero
actionable P0/P1/P2 findings and passed 24 focused checks. Both complete reports
were saved before both temporary review chats were deleted at Dennis's request.

## Completion evidence

Final release suite AFTER the last source/test edit, verbatim:

```text
Ran 283 tests in 178.024s

OK
```

283 passed, 0 failed, 0 errors, 0 skipped. An earlier 283-test pass took 233.265s;
the release pass follows a trailing-blank-line cleanup in one test. The earlier
initial run's inherited Git configuration error was resolved in the run
environment with `GIT_CONFIG_COUNT=0`, without weakening source binding.

All eight trajectories completed 240 days. All 16 saved 120/240-day milestones
were independently reloaded: brain hydration, physical metrics, claims, readiness,
controlled-pair counts and treatment-input aliases reproduce exactly. Source
hashes stayed unchanged for the complete campaign. Combined 240-day results:

| Seed | Physics | Purposeful fires | Materials | Longest life, days | Dreams, each year | Claims | Trial pairs / aliases |
|---|---:|---:|---|---:|---|---:|---|
| 11 | 79 | 1 | charcoal, fibre | 84.94 | 17 / 9 | .667 | 1 / 0 |
| 13 | 84 | 4 | fibre | 75.74 | 8 / 12 | .833 | 34 / 0 |
| 29 | 82 | 3 | fibre | 64.77 | 9 / 10 | .667 | 30 / 0 |
| 37 | 78 | 3 | fibre | 33.43 | 11 / 13 | .833 | 1 / 0 |

There are 66 physical matched pairs, zero predictor-input aliases, and 36 pairs
with differing outcomes at 240 days. These are learning demonstrations, not
Adam's own purposeful fires/reactions. Goal 2 and full Vision eligibility pass
on 0/4 combined clones. All fail purposeful-fire, reaction-count, longevity,
dream and claim gates; physics alone passes on all four. The original T1 gates
remain surprise FAIL, Tier-1 solves FAIL, unknown guesses PASS, both Faraday
coverage gates PASS, two-hour duration PASS.

The original T1 audit was replayed from a detached 30514ec worktree after
recovering exact recorded LF/CRLF source bytes from that commit. A relocation
adapter keeps original absolute input-role paths while the unchanged
source-identity function measures the actual historical executing source root.
All original binding/input/metric/gate checks execute; no report or verification
result is substituted. Its language and paired puzzle measurements reproduce
exactly, including the two failed gates.

Both protected SHA-256 values and all 12 original T1 evidence files still match
the initial manifest. All six experimental flags remain False. No new two-hour
English run started, model promoted, or Vision fork created. No failed scientific
gate is marked DONE. A fresh-copy-only PowerShell qualification command is
provided in the audit chat outputs; safe survival/chemistry/claim improvements
and complete empirical qualification remain future work. Git publication identity
and both final document readbacks are recorded in the shared handoff and final
audit output, rather than embedding a self-referential commit hash here.
