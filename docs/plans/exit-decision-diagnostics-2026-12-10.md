# Exit decision diagnostics: observational slice

Status: observational slice complete; all four selected live cases and observer checks PASS. Exact-final-head CI publication follows commit/push. Based on the policy review at fafa9d6 and unchanged driving baseline 13526cb. Preserve both branches and prior evidence.

## Bounded end goal

Record why the existing route/lane-change owner acts or waits, including skipped checks and mismatched future-speed assumptions, without changing commands, planner timers, route admission or numeric gates. This completes the first implementation slice of the [policy review](highway-decision-policy-review-2026-12-10.md); it does not implement earlier admission or claim a newly safe maneuver.

The observer reads existing route rows, actual decisions, observations, speed-owner results and timer snapshots after the real planner step. It never calls a planner/monitor update, a controller or a command writer. Navigation policy, mapped permissions, coverage, model speed floor, current-gap evaluation, maneuver time, regime, confirmation and dwell are reported separately. A check skipped by the real owner stays not_evaluated. The optional speed proposal's conservative current-gap observation is separate from the lane-change owner's result, and unsupported optional speed proposals do not become new vetoes.

Whole-maneuver feasibility and future-profile agreement remain not_evaluated. The current route speed profile is not supplied to the lane-change time predictor; this is identified without declaring the difference unsafe or certifying an earlier maneuver. Observer errors produce explicit unavailable records and cannot change the actual decision or timer state. Existing hold/source handling remains in place.

## Evidence and validation

Unit checks cover source-epoch disagreement, stale/unknown output, actual evaluation order, rejected authority/readiness claims, optional model scope, duplicate-epoch idempotence, and a twin production-planner sequence. A real-frame writer comparison with injected diagnostic failure requires identical steering/throttle/brake/target-lane commands. Existing route/writer/intent tests remain required.

The explicit reconstruction CLI reads original native epochs and recorded legacy context. It does not step a planner, read future profiles or fill missing camera context from raw lateral truth. Unrecorded free-flow and timer inputs stay unknown. Historical reconstruction is not a fresh observer run or new driving qualification. Original files are read-only and fingerprinted; outputs require new directories. Gap/navigation overlap includes necessary matching and does not establish excess complete-maneuver delay.

### Prospective targeted live cells

Use the existing source-bound tracks, surface specification, request settings and outcomes from tracks/exits/yield_cases.json. Register and fingerprint all sources/model/player/assets/helpers before acquisition. Existing durations and acceptance bars remain unchanged.

| Cell | Duration | Expected behavior | Observational purpose |
| --- | --- | --- | --- |
| awake_yield_behind | 120 s | Yield, match, commit behind the same blocker and physically exit | Observe navigation/gap overlap, actual commitment and profile-assessment limits |
| asleep_yield_behind | 120 s | Same exit | Alternate delivery/cadence regime |
| awake_no_request | 120 s | Mainline, no unsolicited route slowdown/change | No-request outcome and optional proposal separation |
| asleep_no_gap | 120 s | Safe refusal/mainline | Unsafe actual gap result and repeated-observer overhead |

This four-cell set targets a read-only integration/recording change, not a new speed/path policy. Do not inherit the full twelve-cell maneuver matrix or original-road release matrix for each design iteration. If evidence identifies a command-path change or wider effect, expand prospectively. Any functional failure is retained and requires a reviewed change before a replacement; no unchanged retries.

Native acquisition is sequential and isolated from tests/analysis/encoding. Use only a newly verified private player plus distinct backup, explicit build skipping, native-tree/stamp preflight and before/after source hashes. Never launch an archived qualified producer. Keep the existing 15 GiB disk reserve and protected nightly window. The frozen model (0f248764), 129 native dependencies and prior 44 native source-level tests stay unchanged.

Grade the existing whole-drive physical, source, clock, body-clearance, camera 99%, empirical uncertainty 99.7%, layer 95, comfort and tracking contracts without relaxation. Additionally validate recorded diagnostic schema and epochs, absence of diagnostic_error records, actual evaluated-gap failures in the blocked case, no-request classification, and observed navigation/proposal overlap plus recorded commitment in the positive cases. A complete future-maneuver pass is forbidden in this observer schema.

Run required full Python, isolated timing and applicable golden scoring/comfort checks after executable stabilization. Publish scoped results, retained failures, source closure and exact-final-head CI. This slice does not qualify an earlier lane change, arbitrary traffic or the broader original-road release.

## Next slice

The [offline reference-assessment prerequisite](coupled-exit-assessment-2026-12-10.md) is implemented and passes its design checks. Its conditional reference results do not complete actual speed/traffic/recovery feasibility or change navigation admission.

Use the observed blockers to build one non-authoritative assessment of the actual proposed longitudinal profile and lateral path on a common timeline. Only after that assessment and its counterexamples pass should navigation admission be changed. Keep existing controllers, confirmation, source/model limits, physical/deadline checks and numeric bars initially. Review dwell/speed-floor/recovery simplifications separately rather than adding another timing constant.


## Targeted outcome

All four fresh cells pass the unchanged physical, source, clock, model, body-clearance, comfort and layer checks, along with the observational checks. Minimum native camera availability is 99.6631%, minimum layer score is 99.6777, empirical three-sigma coverage is 100%, and maximum lateral estimation error is 0.01836 m. All four have zero diagnostic errors and consistent actual decisions; both positive commitments are recorded. Live current-gap/navigation overlap is 11.459996 seconds awake and 11.499996 seconds asleep. This includes necessary matching and is not proven excess delay. Whole future-maneuver feasibility remains not_evaluated throughout.

Historical reconstruction of twelve prior final drives is separate and supplies no new driving credit. The awake legacy overlap is 11.419996 seconds. Missing legacy free-flow and timer inputs remain unknown.

Validation: 7,361 Python tests passed, 16 skipped and eight expected failures; four isolated timing tests passed plus one existing unexpected pass. All 28 new observer/analysis tests and 122 affected checks passed. The first test's object-address comparison failure is retained; its serialization-based replacement proves observer nonmutation. Full-frame fault injection preserves steering, throttle, brake and target-lane commands. The isolated pure-function microbenchmark p95 is 0.0061 ms on this host, excluding serialization and whole-stack delivery. Live source gates provide the cadence evidence.

No native sources or builds changed. The 129 dependencies and prior 44 native source tests are reused; all 189 private-player files and the distinct exact backup are verified.

Evidence: [aggregate report](../../data/reports/o4_exit_decision_diagnostics_2026_12_10.json) and [timeline](../../data/reports/o4_decision_diagnostics_evidence_20261210/decision-timeline.html). Four byte-identical independent raw copies are published to the AV library; 18 unrelated original-checkout files remain intact. Exact commit, push and CI results are recorded separately after publication. Earlier lane changes, full coupled prediction and the original-road release remain unqualified.
