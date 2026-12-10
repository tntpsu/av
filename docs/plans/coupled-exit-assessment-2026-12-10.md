# Coupled exit speed/path assessment

Status: offline assessment slice complete on the f057bb2 baseline; all selected code checks PASS. No runtime/admission change.

## End goal

Evaluate one explicit speed ramp and the production lateral path on the same time axis. Detect a gap that becomes unsafe during that ramp, include the vehicle body and both lanes, and compute target-lane arrival, completion station and lateral acceleration including the speed-change term. Reuse production path sizing, IDM braking limits and the yield reference slew. Keep the assessment separate from command writers and admission.

The first deliverable is a pure shared assessment plus an offline, causal adapter for the four recorded diagnostic controls. This is a prerequisite for an admission experiment. A reference trajectory passing under frozen current actor velocities is conditional model evidence. It is not a complete maneuver certificate: unqualified future traffic/process uncertainty, vehicle tracking of the proposed speed ramp and recovery remain explicit unknowns. No runtime owner may consume this output as permission.

## Inputs and boundaries

Use immutable timed speed/acceleration knots, an existing LaneChangePath, explicit current actors and footprint/error bounds, declared lane geometry, native epochs and map crossing/deadline inputs. Between knots, integrate constant jerk exactly. Enclose each whole interval using polynomial extrema and conservative body/relative-motion bounds, rather than checking only samples. Keep source and target lane occupancy until the whole rotated body clears. Include y''*v^2 + y'*a in lateral acceleration.

The adapter asks a labeled counterfactual: commit the existing adjacent-lane path now and continue the existing yielding owner's matching ramp, initialized from its recorded cap/acceleration. It uses only that frame's observations and recorded config/map. It must not read later actor states, later decisions, future scenario schedules or truth lateral pose. An unrecorded clipped internal reference or unsupported curve/model stays unavailable. Stronger future ACC/stop/speed ceilings remain unassessed; do not guess them. Current constant-velocity actor forecasts are explicitly conditional. Missing future error growth stays unknown.

## Validation selected before implementation

Use analytical constant-speed and constant-jerk distance/time witnesses; changing speed with identical lateral geometry; current-gap-safe/future-unsafe deceleration and fast-rear controls; a conflict between time samples; rotated-body divider overlap; the mixed lateral-acceleration term; blocked crossing/deadline, source/covariance/missing/invalid inputs, duplicate identity and unsupported profiles. Prove immutable inputs and exact production-slew parity.

Run affected path/yield/diagnostic/comfort/scoring checks, then the required full Python and isolated timing checks. Preserve failures. Analyze the four source-pinned prior recordings as historical counterfactuals, with no fresh driving credit. This slice does not alter or hook into runtime, so it needs no fresh native capture. If runtime integration or driving policy becomes necessary, register its focused awake/asleep matrix first. Full release qualification remains separate under the user's overnight preference.

## Completion and next gate

Publish the same-profile comparison, counterexamples, source closure and exact-head CI. The slice completes when those checks pass and every output preserves conditional scope. Next, supply and validate future tracking/process uncertainty, stronger longitudinal constraints and recovery on this common assessment before changing navigation admission. Do not tune another waiting constant or treat a passing instantaneous gap as the start of avoidable delay.


## Observed results and interpretation

The final analysis selects 82 original frame indices across the four previous observer recordings: 38 per yield drive and three per unaffected control. Both yield histories produce 23 blocked references, seven conditional passes, seven not-applicable frames and one explicitly unavailable clipped/unknown internal reference. Both no-request/no-gap controls produce no invented proposal. These are historical counterfactuals, not new native drives.

| Original history | First current-gap pass: ramp in-lane time | First selected conditional reference pass | Actual minus reference initial speed at that pass |
| --- | --- | --- | --- |
| Awake | 5.647321 s; exceeds the unchanged 5.5 s bar | 5.400792 s, while navigation remains approach | -0.292874 m/s |
| Asleep | 5.647364 s; exceeds the unchanged 5.5 s bar | 5.402712 s, while navigation remains approach | -0.259773 m/s |

The initial discrepancy makes ideal reference tracking an especially material assumption. These selected reference passes do not establish the first feasible actual maneuver or avoidable delay. The comparison IDM calculation assumes zero filtered lead acceleration and is labeled separately from any actual recorded owner prediction.

Rotated-body occupancy is used for clearance throughout the maneuver. It is reported separately from the existing production in-lane ruler and timing bar; it does not create an extra timing veto. Braking demand preserves the ego free-flow target and each actor's observed desired speed as separate inputs. Candidate 1 incorrectly raised those targets; its exact sources, two review witnesses, full passing test log and earlier replay remain retained. Two new negative tests reproduce that missing coverage, and candidate 2 corrects it before final validation. Initial test/fixture and CLI development failures remain retained as well.

## Next implementation gate before admission changes

1. Predict actual speed tracking from current measured state and the same final longitudinal-owner constraints, using the production controller and an independently validated vehicle model/error envelope. Do not replace it with ideal cap tracking or silently ignore a stronger ACC/stop constraint.
2. Supply and validate future traffic tracking/process bounds and a supported response model from current observations. Never use future scenario schedules. Keep unmodeled dynamics explicit.
3. Assess continuation and recovery with the same body/traffic/road envelopes, reusing the existing path and abort owners. Preserve confirmation and fresh commitment checks.
4. Integrate the complete candidate assessment passively first, then register the targeted awake/asleep behavioral experiment before changing the entry-window policy. Measure lost opportunities only from continuously feasible complete candidates. Full highway release qualification stays separate.

Evidence: [aggregate report](../../data/reports/o4_coupled_exit_assessment_2026_12_10.json) and its compressed source-bound bundle. Exact-final-head CI will be recorded separately after commit/push.

Final checks: 38 new tests and 163 affected checks pass; full Python 7,399 passed / 16 skipped / eight expected failures. Isolated timing: four passed plus one existing unexpected pass. Lint and runbook checks pass. All 879 frozen analysis inputs and 1,191 prior producer inputs remain matched; 18 unrelated original-checkout files are preserved. The final source-bound reports keep all 82 selected frames historical and conditional. The two review regressions are included in the final passing suite.
