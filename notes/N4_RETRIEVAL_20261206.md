# N4 TRAIN-family retrieval breakthrough, December 6

This is an optional research decoder and a review handoff, not T1 qualification or model promotion. Main, the six experimental flags, and original saves are unchanged. No two-hour run was started.

The fixed three development folds retain the original family-hash split and exact baseline Tier-1 eligibility: 15, 14, and 13 unique clues. All official test families and each fold's development families are excluded from ranker positives, clue contexts, negative pools, and bridge reference statistics. Official test clue values are never fitted or scored. The original baseline may already have encountered TRAIN words before this protocol; this is decoder development, not a new language-exposure claim.

| Fold | Seven-signal top-120 | Bidirectional top-120 | Recall | Mismatched-clue control |
|---|---:|---:|---:|---:|
| 0 | 13/15 | 13/15 | 86.7% | 3/15 |
| 1 | 11/14 | 12/14 | 85.7% | 1/14 |
| 2 | 8/13 | 10/13 | 76.9% | 5/13 |

Each unique eligible clue is counted once, rather than weighting clues by random puzzle frequency. Every fold individually clears 75%; pooling is unnecessary. All three saved NPZs independently reload and reproduce the exact ranked-answer measurements. Language parameters and exposure counts match the original frozen baseline. Full-puzzle solves remain **0/36**. Retrieval recall is necessary but insufficient for the 75% solve gate; no qualification claim follows from this result.

## Representation

For each word, compute the frozen language model hidden state with that word alone at each of the six context positions, other positions BOS, then average. Center hidden and output vectors using allowed TRAIN-family vocabulary only and normalize per word. For the complete clue, IDF-average its known content words. Sum both association directions: candidate hidden to clue output, and candidate output to clue hidden. Add its standardized score to the standardized existing seven-signal score with fixed equal weights. The equal blend was selected on TRAIN development only; both weights 1 and 2 passed the exploratory folds, and 1 was frozen before the formal replay.

Only two shared centering vectors are persisted. No per-answer learned table, definition bank, eligibility list, puzzle seed, or hidden answer is available to inference. Candidate vocabulary and the 120-unique-word limit are unchanged. Scores normalize over the full slot-length candidate universe before crossing patterns are applied, keeping the objective independent of assignment order. Legacy checkpoints and runs without the new option retain their existing decoder behavior.

`--clue-bridge` explicitly opts in and implies `--clue-ranker` in `tools/roadmap_english.py`. Decoder fitting remains outside the required language-training duration. No live checkpoint is overwritten or automatically promoted. `tools/crossword_decoder_study.py --clue-bridge` runs short TRAIN-only studies and refuses an existing output directory.

## Reproduce and review

Use OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1, PYTHONHASHSEED=0, GIT_CONFIG_COUNT=0. Run each fold 0, 1, 2 from this worktree:

```powershell
python tools/crossword_decoder_study.py --baseline C:\Users\denni\5star\saves\world.english.npz --definitions C:\Users\denni\5star\saves\task1-fixed-20261204-185048-cadc3d42\definition-banks.json --output <fresh-directory> --fold <fold> --clue-bridge
```

Evidence lives beside the isolated checkout under `../n4-dec6-verified-fold-{0,1,2}/`: frozen fit/development banks, source/input SHA bindings, before/after puzzle and retrieval results, saved candidates. Chat outputs contain `n4-dec6-replay.py` and `n4-dec6-replay.json` with independent reload checks and the mismatched-clue ablation. All candidates are research copies. Reports bind raw source hashes; the recorded HEAD predates this commit but unchanged file hashes are accepted by the existing provenance checker.

Gemini: first-pass review the branch against `dee05cb`, including family exclusions, fair-play inference, source/model provenance, pattern score invariance, persistence compatibility, and training duration. Forza: independently crosscheck. This branch is for review, without merging main or promotion. The study's stricter `ready_for_two_hour_qualification` remains false because full solves are still below 75%; discuss the next solver/ranking work after review before spending a two-hour run.

Validation after the final source/test edit: full unittest discovery **301 tests passed in 188.862s**, no failures/errors/skips. Fresh independent read-only review reported **no actionable P0/P1/P2**, with 55 targeted tests plus independent hidden-averaging, pattern-invariance, legacy-NPZ and orphan-state checks. Its report is preserved in chat outputs; the temporary review chat was deleted per Dennis's standing instruction. Gemini's first-pass and Forza's crosscheck remain pending.
