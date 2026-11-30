# Candidate 8 integration review - November 30, 2026

## Prepared result
Local review/candidate-8 checkout is based on the actual GitHub branch head
1b0b29cd10c75619b99114995269948e200ed5c2, verified through GitHub on November30.
Unlike earlier independent draft histories, this is a proper descendant of repository
history. Git objects were copied read-only from the existing local repository into an
isolated review repository; no live working tree or its Git metadata was changed.
A detached baseline worktree at the same commit supplies the comparison implementation.

Reviewed C8 source is from Forza's frozen manifest. All8 manifest hashes verified before
copy. Eleven intended code/test/tool files copied byte-for-byte, listed in
c8-source-hashes.json. Existing files changed: sim/bioexams.py, sim/plant_teaching.py,
sim/slowmodel.py, tests/test_water_cues.py. New files: sim/conditional.py;
tests/test_biology_context.py, test_condition_integration.py, test_matched_timelapse.py;
tools/biology_context_test.py, context_life_test.py, context_same_stream_test.py.
No candidate Python files were missing from the baseline unexpectedly. Other baseline
Python files match the candidate after line-ending normalization. General learning,
world rules and English implementation retain the verified baseline code.
The water-cue fixture change removes newly added input_layout when emulating an OLD save;
it is needed to test genuine unversioned migration, not to suppress a real load failure.

MATCHED_TIMELAPSE=False and CONDITIONAL_CONTEXT=False. No live install, GitHub push/merge,
production activation, saved-model promotion or8-hour run occurred. Real local main/test
working trees are on other revisions, so future installation is a separate reviewed step;
this report compares against the selected published branch, not arbitrary local changes.

## Validation
python -m unittest tests.test_condition_integration tests.test_matched_timelapse tests.test_biology_context tests.test_water_cues -v
35 tests PASSED in2.170s. Covers numerical save hardening, old/experimental formats,
separate heads, disabled behavior, base protection, matched scheduling and old water-cue
migration. The prior154-test full suite is Forza-reported on the same candidate code;
GPT did not rerun the full suite or world simulations. Syntax/diff checks pass.

## Actual-save compatibility on private copies
Four source files were read/checksummed and copied only: the main world; the test-world
world, trained English NPZ, and English position JSON. Their originals and copies retained
SHA256 before/after all checks. Private snapshots/results stay outside this repository
under outputs/c8-save-compatibility and must NOT be committed or uploaded with code.

notes/review_saved_compat.py exercises both copies under baseline, integrated OFF and
integrated flags-ON LOAD-ONLY, six cases total. Network is denied. Brains are explicitly
initialized as engine does, since normal World loading is lazy; each case initializes one
SlowModel. Roundtrip writes go to separate directories, with companion bytes copied intact.
Loaded full-world state and unknown predictions match baseline in both flag modes,
excluding only new input_layout metadata. World/RNG/brain roundtrips are exact. The trained
English arrays/vocabulary/token count/loss match baseline and survive companion roundtrip.
Existing English optimizer restart-on-load behavior is unchanged; no English training ran.
A single tick on baseline and integrated-OFF copies produces identical world-state hashes,
including learned brain state. No tick or teaching ran with flags ON. The main save has no
English companion; the test save has the trained one, as expected. Initial ticks45076/50836.
See c8-save-compatibility-summary.json for non-sensitive outcomes. No claim that one-tick
checks replace prolonged runtime validation or authorize activation.

## Limits and next action
Forza's frozen C8 longer-horizon evidence is encouraging, including the113/127/131/137
240-day outcomes. Correct labels still trailed scrambled on one13-day dry aggregate;
retain that caveat rather than claiming every control/slice dominates. Current preparation
integrates exactly reviewed code without tuning it.
Forza can validate the exact prepared commit/full suite/defaults before any installation
or release decision. Recheck remote head before pushing; preserve unrelated local edits.
Neither an experimental test brain nor schema1/2 conditional saves should replace actual
Adam. Compatibility checks use existing normal saves without conditional data. No schema1/2
migration is implied; intentional rejection remains documented in sim/conditional.py.

Both flags remain OFF. Any activation and the deferred8-hour run require a separate decision.
Use the Drive quick checkpoint for handoff and a fresh GPT chat for the next review.
