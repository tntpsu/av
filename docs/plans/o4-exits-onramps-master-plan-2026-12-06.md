# O4 highway exits and on-ramp merges — implementation plan

Current order, confirmed 2026-12-10: **finish the bounded [exit coordination milestone](exit-coordination-2026-12-10.md), then active on-ramp merging**. The [behavior/capability roadmap](../agent/capability_roadmap.md) connects observable behaviors, dependencies, evidence and proposed later outcomes. Diagnostics and offline reference assessment are completed prerequisites; live coordinated admission and release are still pending. Keep further traffic features, sensors and general rule cleanup outside this milestone.

The dated qualification history below remains tied to its tested source.

Prepared 2026-12-06; updated 2026-12-09. Camera-led physical exits pass the complete registered simulated driving qualification: 16 exit cases, 10 feature-on comparisons, 78 original highway cells and four default/rollback probes. Exit mode remains explicit opt-in. On-ramp advisory/source foundations are developed on isolated draft PR #6; passive runtime advice and future execution/holding/abort qualification precede active ramp merging. Canonical outcome: `docs/agent/roadmap.md` O4. The prior qualification applies to its tested code. Model, controller gains, speeds, source gates and default configuration remain unchanged; the current review branch changes a shared reference writer and needs its own release qualification.

2026-12-09 traffic review branch: two new reactive levels (12/24cars) pass12targeted awake/asleep checks with explicitly constructed130m/140m positive insertion slots and tight25m blocked flow. Complete actor recording and a reproduced path-origin station-revision fix are included. This changed writer is not covered by the earlier108-case historical qualification; separate frozen original-road qualification remains pending before release. On-ramp PR6 remains unmerged. The original archived app was overwritten by an implicit development build; five files remain unrecovered, while all108recordings/source/pins/results are verified intact. Current evidence and limits: `data/reports/o4_exit_traffic_levels_2026_12_09.json`.

The car must reach its intended exit lane before the gore, follow the exit branch continuously, and merge from an on-ramp when a valid gap exists. A blocked or late exit stays on the mainline and reports a missed exit. Unknown rear/side traffic is not a clear gap. The current simulation retains explicit assisted localization and GT lane-traffic tables; camera/front radar alone do not establish rear coverage.

## Entry gate — completed2026-12-07

The exact-source perception qualification is complete (`perception-lane-feedback-integration-report-2026-12-06.md`): fresh paired comparisons and all39registered cases in both display states, followed by normal-default probes, complete evidence, regression/CI and rollback. Keep the trained segmentation checkpoint frozen. Preserve the current physical uncertainty, age, source, comfort and scoring limits.

## Ownership and dependencies

The implementation agent owns each slice through code, scenario registration, independent evidence and CI. The map/track contract comes first, route intent consumes that contract, exits consume both, and merges additionally require declared rear/side traffic coverage. Perception, control and traffic source flags must survive every route-state transition. Each slice remains opt-in until its registered cases pass.

## First slice: topology and passive route intent

Extend the existing track/map representation to describe persistent lane and boundary IDs, lane-count/width transitions, branch connectivity, exit-lane membership and gore/no-cross areas. Keep one map geometry source shared by planning, rendering and independent grading. Do not create a second parallel lane-change controller or route-specific steering gains.

Expose route intent without steering changes first: approach, prepare exit, exit selected, missed exit, merge approach, wait, merge committed and abort. Derive the preparation distance from the existing planned lane-change length, speed, lane sequence and available braking/holding space; do not select an arbitrary deadline from successful runs.

Before steering at a branch, register the paint/gore/occlusion coverage the observer must handle. The current model was qualified on the registered mainline scenery, not unseen exit markings. If perception misses the unchanged requirements, collect separate development/validation drives and reserve a fresh whole-drive final holdout before training a candidate. Keep release/test captures out of tuning, retain failed candidates, and repeat the original39×2regression plus the new topology cases after any weight change. A map branch must never substitute perfect lateral pose when paint becomes ambiguous.

## Second slice: exits

**Slice 2a and static slice 2b research implemented on 2026-12-07:** Connected flat-road placement, seam checks, full covariance coordinate transform and a quarantined camera candidate are available (`o4-connected-geometry-handoff-2026-12-07.md`). Unioned pavement, actual clipped paint and physical gore render through an opt-in preview (`o4-junction-surface-2026-12-07.md`). The actual car camera/hood study verifies native projection and root-render controls; the frozen decoder's observed-point p95 error is 1.08–2.05 px. Ten of eleven static images have unique paint hypotheses; one retains a partial pose with unresolved identity and stays unavailable. The original 80% native-pixel diagnostic failures remain preserved; its exact 60.4–71.1% representational ceiling makes it unsuitable as a retraining/release gate. No moving qualification follows from these images. See `o4-mounted-camera-visible-paint-2026-12-07.md` and the seven preregistered cases in `o4-controlled-exit-cases-2026-12-07.md`.

**Moving slice 2b validated in shadow:** The continuous observer jointly propagates/conditions station, lateral position and heading with full covariance, original native image/own-sensor epochs and explicit overlapping paint identities. Two fresh awake/asleep captures and four replays pass the unchanged research limits; ideal scalar simulator-GNSS assistance remains declared. Conservative matching acceleration has exact numerical state/decision parity. Alternate charts are coordinate studies, not physical exit completion. See the moving-junction contract above.

**Physical exit slice qualified (2026-12-08):** All16registered physical exit cells,10matched feature-on candidates,78original highway cells and4loading/rollback probes pass. Feature-off fork comparator failures and the first final native-delivery miss remain retained. Execution stays opt-in; the normal camera-led highway default is unchanged. See `o4-physical-exit-execution-2026-12-08.md` and `data/reports/o4_exit_execution_qualification_2026_12_08.json`. On-ramp merging is the next O4 slice; no merge or real rear/side sensing qualification follows from this exit milestone.

Reuse the existing lane-change planner and all-writer path interface to reach the exit lane. Carry a continuous planned path through the branch. A topology/frame change must transform the estimated state and covariance with declared map geometry; it must not reset a moving car to a spawn-lane prior or introduce a perfect body/lane pose.

Register controlled cases before implementation: intended exit, stay on mainline beside an exit, blocked exit, late request/missed exit, curved exit, taper/paint loss and a follower-triggered aborted preparation. Passing the gore must never provoke a forced crossing or abrupt path jump.

## Third slice: on-ramp merges

**On-ramp foundations already developed separately:** Advisory gap/speed planning, world-input replay and native observation/current-camera-uncertainty controls pass on the isolated `codex/onramp-gap-planner` branch, with exact-head CI at `6019610`. [Draft PR #6](https://github.com/tntpsu/av/pull/6) remains unmerged. Next: passive runtime/recorded/PhilViz advice, then future tracking/process uncertainty and source-lane holding/abort ownership before an opt-in physical ramp executor. Those four 35-second mainline source controls do not qualify an executed merge; traffic observations remain explicit simulator assistance.

Add a merge intention and gap-wait state using the same traffic/behavior abstraction. Require valid relevant traffic coverage, match the available gap using the existing speed planner, and commit through the existing lane-change path machinery. Define the safe wait/abort behavior before enabling the merge. Record whether rear/side evidence is simulated assistance or unavailable.

Register free-gap, occupied gap, fast follower, closing gap after commit, blocked merge, stopped traffic and unavailable rear-evidence cases. Use the existing physical feasibility and reachable-abort checks; new scenarios do not justify broader speed/gain limits.

## Tests and release sequence

1. Map topology/frame/covariance continuity, branch identity, observed versus inferred boundaries and route-state transitions.
2. All-writer source-isolation and path-continuity checks, including PP/Stanley/NMPC/blends and inter-frame updates.
3. Route-intent recording, replay, independent physical grading and shared PhilViz/CLI failure visibility. Video export labels identify exit/merge/wait/abort/missed-exit states.
4. Frozen scratch-only preflight, then controlled exits before merges, both awake/asleep. Preserve the first failed or invalid qualifying attempt and diagnose before a new round.
5. Original39×2regression plus the newly registered cases and their declared traffic/source/route completion gates. Keep all existing safety/quality/uncertainty thresholds and retained warnings: moving camera command availability >=99%, per-case empirical three-sigma coverage >=99.7%, measured lane-position error <=0.10m, three-sigma position/heading-displacement allocations <=0.10m each, delivery allocation <=0.05m, total clearance uncertainty <=0.30m, and absolute input/accepted-image deadlines <=0.20s. Existing comfort/scoring bars remain unchanged.
6. Promote only qualified source/configuration, prove normal loading and rollback, publish qualified recordings, update freshness/history and verify current-head CI.

Acceptance is demonstrated route completion with no gore crossing, unintended lane crossing, collision, emergency stop, privileged lateral-feedback repair or unreported assistance. Exact scenario counts/durations and completion criteria are preregistered in the topology/scenario slice, before collecting qualifying runs.
