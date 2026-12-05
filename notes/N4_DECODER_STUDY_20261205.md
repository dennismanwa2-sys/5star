# N4 decoder development — December 5, 2026

Owner: GPT. Status: **IN PROGRESS / NOT QUALIFIED**. This branch is isolated from
Forza's N1 edits on main and Gemini's N2/N3 game work. No new two-hour run, live
checkpoint replacement, promotion or Vision fork was performed.

## Starting evidence and development protocol

The completed `task1-fixed-20261204-185048-cadc3d42` run passed four language/time
gates but solved 0/12 Tier-1 puzzles. Its artifacts are immutable. Development
starts from the exact original English baseline SHA
`63bce9f34810c1b80716cb73b2abe0efaf8d73e8cc78a3307858f7c6672bd923`, not its tuned
candidate. Baseline exposure before the T1 protocol is unknown.

Official held-out clue values are not used for fitting or development scoring.
Their answer-family identities are used only to exclude positives, clue tokens,
and negative candidates. The existing TRAIN definition bank is split by lexical
family using SHA256(`n4-development:` + family). Development families are also
excluded from all three training roles. All eligibility comes from the original
baseline, before fitting; frequency >=500, lengths 3–5 and the existing proper-
subject filter are unchanged.

There are 42 eligible Tier-1 TRAIN words. Outcome-blind fold feasibility counts
were: five folds 10/11/8/7/6; four folds 12/7/14/9; three folds 15/14/13. Three
folds were selected before their solve outcomes were measured, preserving the
12-word minimum and all original predicates. The preliminary broad-development
experiment's 1/12 result did not apply the full eligibility filter and is NOT
qualification evidence. It is superseded by the strict study below.

## Implementation

An optional shared ranker learns seven coefficients over frozen English signals:
input-vector mean, IDF-weighted input mean, first-three-token input mean, maximum
input similarity, IDF-weighted output similarity, clue-context language
probability, and training-frequency prior. No clue/answer lookup is stored.
Fitting and inference call the same feature function. Language parameters,
counts, vocabulary and optimizer state are not trained by this fitting step.
Coefficients persist in the disposable NPZ and are shape/finite-checked.

Models without coefficients retain the legacy inference path. The training
driver enables this research decoder only with `--clue-ranker`; it is not a new
production experimental flag and does not enable any of the six existing flags.
All qualification thresholds and source/input bindings stay intact. The normal
checkpoint is not changed to activate this failed research candidate.

`tools/crossword_decoder_study.py` writes a fresh directory, checks baseline and
input/source identities, freezes development eligibility, captures candidate
domains from the public view before opening the grader, and checks that language
arrays remain unchanged. It does not score official test clues or run a trainer
for two hours. Its readiness field is a development preflight, not a gate pass.

## Strict results

Each fold uses Tier-1 puzzles at seeds 201–212, separate from qualification seeds
901–912. Fitting defaults were selected on TRAIN-family development data only.

| Fold | Eligible development words | Clean fit examples | Legacy full solves | Shared ranker full solves | All answers present in initial domains |
|---|---:|---:|---:|---:|---:|
| 0 | 15 | 138 | 0/12 | 0/12 | 7/12 |
| 1 | 14 | 149 | 0/12 | 0/12 | 3/12 |
| 2 | 13 | 158 | 0/12 | 0/12 | 0/12 |

Aggregate: **0/36 before and after; 75% development gate FAIL**. No search budget
was exhausted. With the current top-120 domains, 26/36 puzzles omit at least one
true answer, so a larger search budget alone cannot solve those cases. Candidate
retrieval/representation needs improvement before another expensive qualification.

Saved development candidates were independently reloaded. All before/after rows
replay exactly, source and candidate hashes bind, language parameters remain
identical to the original baseline, and original world/English hashes and six
False flags remain intact.

Other development-only probes (linear projection, clean-definition InfoNCE,
shared attention/residual adapter and whitening) did not produce a convincing
improvement. No settings were tuned on official held-out clue outcomes and none
is represented as a successful decoder.

## Review and release checks

The first fresh independent review found one P2: optional decoder fitting and
checkpoint-saving time could count toward the required two-hour language phase.
`finish_training` now freezes that clock before either operation, reports decoder
seconds separately, and gates only on language-phase duration. A regression test
calls the actual finalization helper: 7,190 language seconds plus 20 decoder
seconds must FAIL; 7,200 plus 20 must PASS. It also exercises real save/reload.

Final full suite after the last source/test edit:

```text
Ran 296 tests in 322.841s

OK
```

296 passed, zero failed/errors/skipped. The second fresh independent review found
zero actionable P0/P1/P2 defects, independently checked both timing boundaries,
and passed four focused checks. Both complete reports were saved before the two
temporary review chats were deleted. Saved candidate replays and protected-save
checks also pass. N4 is not DONE, this branch is not a qualified
model upgrade, and a two-hour run remains on hold because the development gate
failed. Forza approval and all five T1 gates remain required for completion.
