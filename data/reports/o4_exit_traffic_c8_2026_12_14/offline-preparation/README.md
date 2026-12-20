# Exit coordination: offline preparation, December 14, 2026

This package adds supplemental causal grading, a guarded sequential runner, an audited **draft** release inventory, and a labeled reference video. It lives outside the frozen C8 runtime and grants no driving qualification. B05 traffic-exit coordination remains incomplete.

## Completed and checked

- **82 focused tests pass** in `tests-source-attestation.log`. They cover causal safety negatives, original source/actor/epoch identity, evaluator drift, measured stimulus duration, protected scheduling windows, storage admission, retained failures, comparison handling, and resumable execution. Runner tests use synthetic commands; they are not native driving evidence.
- The original C6 whole-drive grader was invoked by `causal_grader.py`, followed by independent source-bound future-assessment replay. The historical drive remains **NOT_MET**: moving-camera availability failed, and the selected rear actor did not exercise the required fast closing stimulus. Current-safe/future-unsafe observations replay exactly at frames 615, 674 and 688; these alone cannot establish the complete challenge.
- The final diagnostic report binds the evaluator helper, frozen C8 plan/head, all **665 Python source pins**, and original inputs before and after grading. It does not assign the C8 producer identity to old C6 recordings. See `artifacts/c6-diagnostic-source-attested/causal-report.json`.
- The independent C8 audit checks all **1,429 frozen file pins**, with zero drift and unchanged runtime HEAD `d8c73cad6af2af12fdee13a79df8a74c4d725b5f`. See `artifacts/frozen-c8-source-audit.json`.
- The campaign dry run reports `DRY_RUN_ONLY`, 136 cells, and `execution_started: false`. No campaign was scheduled or launched.

## Supplemental causal grader

`causal_grader.py` invokes the existing whole-drive gates and adds only the registered family's causal checks. A failed whole-drive result stays failed. The component always reports `qualification_credit: false`; the final release evaluator must assemble the complete evidence.

- Fast rear/future unsafe: a named target-lane actor must actually close from behind for the existing measured duration, while an independently replayed, qualified same-source candidate establishes current-MOBIL-safe but future body/braking-unsafe behavior. A commit on that unsafe witness fails.
- Follower-limited slowing: independently reproduce the own-lane follower constraint, preserve the normal longitudinal owner while constrained, and verify the named actor's measured response and original braking bound.
- Recovery: require a real commit, subsequent target-lane threat and abort, reachable nonnegative recovery clearance, and the actual vehicle body back inside the original lane. Avoidance without an exercised abort does not count. The existing scripted acceleration fixture establishes **old-owner recovery parity**, not coverage of a new forecast model outside its fixed-desired-speed domain.

The grader imports unchanged production submodules without starting the application entry point. It never unpickles a captured prediction artifact. Original acquisition, receipt, surface, registry, raw recording and model/source bindings remain required.

## Release inventory and runner

`artifacts/prepared-matrix-final/matrix.json` preserves all **118 existing cells**, durations and comparison arms, and adds **18** coordination/control cells across awake and asleep regimes. Nonpassing comparison evidence is retained as comparison evidence, never converted to a qualifying pass.

The 136 bound cells total **14,320 drive seconds (3.98 hours)** before startup, grading, cleanup and further cases. Their complete-output reservation is **74.68 GiB**, using the measured 5.6 MB/s allocation rate, plus the existing **15 GiB free-space floor on each volume**. The earlier 3.3 MB/s estimate is not used.

Two required preparation families remain explicitly **UNBOUND**:

1. Multiple lane changes to prepare for an exit. Pass-and-return lane-change evidence does not establish this behavior.
2. Exit-lane preparation on curved roads. A curved exit that starts in the exit lane establishes branch following, not lane preparation.

`campaign.py` is ready for prospective registration and testing, but rejects this draft for execution. Before sealing: finish the six-cell model qualification, enabled awake/asleep positives, matched comparisons and causal/control families; bind the two missing families, current exported assets, complete helpers/player/environment, and final release evaluator; then save and verify a separate unattended schedule.

The runner preserves 01:30–05:30 America/New_York and existing jobs, reserves bounded capture plus cleanup/grading time, checks actual SSD identity and the entire remaining storage budget, runs captures sequentially, retains failures without retry, and resumes only an unchanged verified successful prefix. It cleans up only its own timed-out process group. `CAPTURE_MATRIX_COMPLETE` is not a release verdict.

## Reference video

[Continuous labeled model-check drive](review/model-check-existing-exit-planner.mp4) — 93.63 seconds, front and overhead views, speed and maneuver labels, no cuts. This is the first C8 awake yield-behind **model check with existing exit admission and new coordination in shadow mode**. It is not the pending enabled traffic-exit result. The `.evidence.json` sidecar binds the original recording SHA and scope.

## Reproduction

Use the existing C8 Python environment from this package directory:

```sh
../exit-traffic-coordination-c8-20261213/repo/venv/bin/python -B -m pytest -q tests
python3 -B campaign.py artifacts/prepared-matrix-final/matrix.json
```

The grader takes a bound manifest and a **new** output directory. Its retained diagnostic run exits 3 because NOT_MET is the expected result; do not retry a native drive or overwrite a retained attempt to change that verdict.

Development logs remain intact. Initial offline collection hit an application-entry-point logging side effect; the namespace-only import removed that side effect. One early synthetic fixture retained an unrelated witness after making its source unavailable; the fixture was corrected. Adapter development also exposed clock-byte decoding, out-of-chart body projection and separate actor/lane counts, all covered by the final tests. These were offline tool issues, not new runtime fixes or native acquisitions.

## Next acquisition

C8 remains frozen with three awake model cells passing. Resume only the original three unacquired asleep cells using `../exit-traffic-coordination-c8-20261213/resume_frozen_model_checks.py --resume-after-remote-pause` after host/source/storage checks. Its prospective continuation note preserves the original controller and corrects only the stored admission-plan-hash lookup. All-six independent qualification and exact-head CI must pass before preparing the enabled traffic exit. Stop and retain any functional failure.
