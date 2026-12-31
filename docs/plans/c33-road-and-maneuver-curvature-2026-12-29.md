# C33 — keep road and maneuver curvature distinct

End goal: current-speed traffic exits and supported recovery retain the correct
controller owner throughout the maneuver. B05 remains active; B06 on-ramps
follows and B12 higher speed is separate. No perception retraining, speed change
or new road-user/world feature belongs to this correction.

## Observed failure

After the C32 scorer correction, three original independent drives fully regrade
PASS. A corrected owned-lock coordinator then acquired the next fresh case,
`awake_close_ahead_recovery_core`. Acquisition, physical driving, source and all
7,576 operating-support rows passed. The outward lane change committed and
completed, but the required reachable return never occurred. The grader rejected
it and the worker stopped; no retry was made and all raw/STOP/reports remain.
The C32 campaign is incomplete: three passing, one failed, twenty untouched.

The source-bound road is straight with a 6.5m/s limit. At 6.502276m/s, the
minimum-jerk lane change is 33.468098m long. Adding its curvature to the steering
horizon creates a preview around 0.0183/m. The regime router mistakenly reads
that combined horizon as **map** curvature, above its unchanged 0.015/m road
ceiling. It switches to Stanley at 286.699898s while the admitted path is active.
The independently checked return owner requires LMPC and correctly refuses.
Higher-speed design paths were longer and did not expose this source mixup.

## Correction

The lane-change reference composer copies the current road horizon before
adding maneuver curvature. Map-based regime selection consumes that road-only
snapshot in the existing handoff-horizon mode. Steering and feedforward keep
the original combined reference. The composer clears its owned snapshot when
the path is idle, and invalid or missing snapshots retain the existing preview
and fallback. Legacy entry-preview mode is unchanged.

This fixes the geometry source; it does not pin LMPC onto actual tight roads,
lengthen a path to hide a handoff, widen a threshold, force a return, remove a
source/ownership check or change the lateral acceleration budget. Real road
curves still select their existing controller; all return admission and physical
containment/comfort gates remain.

## Validation and release sequence

1. Preserve the failed recording and reproduce its exact low-speed geometry in
   software. The baseline reproduction fails four checks; the candidate passes
   the path-wide controller test, real tight roads of both signs, composite
   feedforward, stale snapshot cleanup and malformed-source fallback. Existing
   lane-change, cancellation, return and mirrored sign/harness checks pass.
2. Complete all required Mac, isolated timing, scoring/comfort and original
   all-step exact-tree CI on the frozen candidate. Audit native input equality;
   reuse the existing native/player evidence only while every input matches.
3. Acquire fresh source-bound selective designs: the existing low-speed ahead
   departure exercises the corrected short-path routing; the behind recovery
   exercises measured cancellation/return; retain coupled and matched off
   controls. Inspect actual controller ownership in the changed maneuver.
4. If all pass, freeze a new development-disjoint independent 24-case campaign.
   The exact low-speed ahead recovery remains required there. These two files
   are MODEL_SOURCES; old C32 grades cannot qualify C33. Include the failed C32
   drive in the diagnostic/development exclusion ledger. Never relabel it or
   retry unchanged behavior.
5. Bind a real passing receipt to the enabled current traffic-exit and multi-lane
   families, including intermediate blockers, successive hops, fast followers,
   insufficient road, no request and matching controls. Complete existing scoped
   physical and release checks before closing B05.

Keep 350s whole model drives, full 12s prediction horizons, original numerical
bounds, source/freshness/body/braking/comfort gates and explicit simulator/GT
assistance. New captures remain separately scheduled 20:00–08:00, avoid the
protected 01:30–05:30 jobs and stop by 08:00. Offline analysis may run while the
host is idle outside protected jobs. Display-on/validated Jump-present remains
the authorized profile; no asleep or disconnect dependency is reintroduced.
