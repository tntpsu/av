# O4 highway exits and on-ramp merges — implementation plan

Prepared 2026-12-06. Status: topology/passive intent and connected-geometry/candidate-handoff slices implemented on 2026-12-07. Junction surface/static camera preview is also implemented; its frozen CNN development screen failed. Candidate feedback remains blocked; mounted-camera junction evidence, road membership and station covariance qualification precede physical exits, before merges. Contract/evidence: `o4-topology-route-intent-2026-12-07.md` and `data/reports/o4_route_intent_slice1_2026-12-07.json`. Canonical outcome: `docs/agent/roadmap.md` O4. This plan does not change runtime defaults, speeds, controllers or sensors.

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

**Slice 2a implemented on 2026-12-07:** Connected flat-road placement, lane seam checks, full covariance coordinate transform and a quarantined camera candidate are available. Native read-only geometry loading and inspection/export share the same map source. See `o4-connected-geometry-handoff-2026-12-07.md`. The candidate does not activate branch driving. Slice2b surface foundation is implemented: unioned pavement, clipped paint and explicit physical gore render in Unity. Seven corrected static pairs have100%teacher/RGB agreement but fail the frozen CNN development screen. See `o4-junction-surface-2026-12-07.md` and `o4-controlled-exit-cases-2026-12-07.md`. Representative mounted-camera evidence, unique road-image membership and longitudinal uncertainty propagation remain before all-writer exit integration and physical cases.

Reuse the existing lane-change planner and all-writer path interface to reach the exit lane. Carry a continuous planned path through the branch. A topology/frame change must transform the estimated state and covariance with declared map geometry; it must not reset a moving car to a spawn-lane prior or introduce a perfect body/lane pose.

Register controlled cases before implementation: intended exit, stay on mainline beside an exit, blocked exit, late request/missed exit, curved exit, taper/paint loss and a follower-triggered aborted preparation. Passing the gore must never provoke a forced crossing or abrupt path jump.

## Third slice: on-ramp merges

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
