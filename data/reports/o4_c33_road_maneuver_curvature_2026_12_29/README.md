# C33 road/maneuver curvature boundary

The fourth C32 independent recording acquired validly and passed source,
physical and operating support (all 7,576 rows). It completed the outward lane
change but never performed the registered reachable return. The grader rejected
it; the original raw, grade error and STOP remain. Three earlier cases pass on
their original C32 source; twenty cases remain unrun. No qualification is issued.

`recorded-diagnosis.json` binds the original HDF hash and primitive observations.
At 6.502276m/s, the 33.468098m maneuver adds about 0.0183/m curvature to a straight
road's horizon. The controller erroneously treats the combined reference as map
curvature, crossing the existing 0.015/m road ceiling and switching from LMPC to
Stanley. The return owner then correctly refuses an unsupported controller.

The candidate preserves the road-only horizon for map-based regime selection
while retaining the composite maneuver reference for actuator feedforward.
Idle snapshots are cleared; malformed/missing snapshots preserve existing
fallback; legacy preview mode and all numerical/controller/return gates remain.
The exact captured geometry reproduces four failures on the baseline and passes
after the correction. Real tight roads of either sign still invoke their guard.

Validation so far:

- Initial regime/reference/selector/return checks: 162 pass.
- Lane-change, cancellation, return and mirrored lateral-sign/harness checks:
  263 pass (overlaps the initial set; counts are not added).
- Final preview suite: 15 pass.
- Original expected baseline: 4 fail / 11 pass, retained in the report.
- A command named a nonexistent `test_lane_change.py`: zero tests collected;
  no credit claimed. Corrected invocation uses `test_lane_change_behavior.py`.

Only `av_stack/lane_change_reference.py` and `control/pid_controller.py` change
among the 66 model-source files. All 212 native build inputs match the existing
source-bound player and native evidence exactly; no native rebuild is needed.
The Python model identity changes, so previous C32 model grades cannot qualify
C33. Full code checks/CI and fresh selective/model qualification remain required.

No perception weights, speed limits, curvature ceilings, lateral budgets,
uncertainty bounds, source freshness, comfort rules or recovery-owner gates are
changed. No failed recording is relabeled or retried unchanged.

See [the scoped plan](../../../docs/plans/c33-road-and-maneuver-curvature-2026-12-29.md).
