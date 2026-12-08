# O4 highway exits and on-ramp merges — implementation plan

Prepared 2026-12-06; updated 2026-12-08. Camera-led mainline feedback is released. Physical exits pass focused native qualification; the complete frozen matrix is scheduled separately for 21:00 EST. Isolated advisory planning, world-input replay and native mainline/current-camera-uncertainty source controls now pass targeted development checks; live merge integration follows qualified exits. Canonical outcome: `docs/agent/roadmap.md` O4. Keep the waiting exit candidate frozen.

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

**Current slice (2026-12-08):** All16physical exit cells and10feature-on comparisons pass. The18valid original highway captures pass partial analysis;60original cells and4default/rollback probes remain for the user-requested one-time21:00EST qualification. Daytime design checks stay selective. Feature-off fork comparators and both display interruptions remain reported. Full milestone release/publication/exact-final-head CI remain pending; merges are the next separate slice.

Reuse the existing lane-change planner and all-writer path interface to reach the exit lane. Carry a continuous planned path through the branch. A topology/frame change must transform the estimated state and covariance with declared map geometry; it must not reset a moving car to a spawn-lane prior or introduce a perfect body/lane pose.

Register controlled cases before implementation: intended exit, stay on mainline beside an exit, blocked exit, late request/missed exit, curved exit, taper/paint loss and a follower-triggered aborted preparation. Passing the gore must never provoke a forced crossing or abrupt path jump.

## Third slice: on-ramp merges

The [native camera/observation component](o4-native-camera-merge-shadow-2026-12-08.md) now passes four fresh 35-second traffic/empty controls in both display regimes. It retains the full current camera covariance and uses a conservative conditional gap forecast, with no command authority or physical merge credit. Native capture is complete for this source primitive; passive runtime/recorded/PhilViz binding, future tracking/process/holding qualification and physical ramp integration remain. The raw simulator own pose is grading evidence, never camera repair.

A second isolated [world-input/shadow component](o4-merge-world-shadow-2026-12-08.md) passes 16 input cases and 394 focused checks. It consumes explicit synthetic world snapshots and writes replayable advisory HDF5 artifacts, with complete coverage, geometry/permission and source-age guards. The native mainline/current-camera component above supplies the next source gate; runtime binding and full ramp execution remain subsequent gates. No frozen exit input changes.

The first advisory planning component is implemented in isolated branch `codex/onramp-gap-planner`. Its detailed contract, acceptance results and subsequent native-integration gates are in [the on-ramp gap/speed plan](o4-onramp-gap-speed-planner-2026-12-08.md). All 18 headless cells and 239 focused tests pass; these results provide no physical merge or new sensor qualification. Preserve the frozen exit checkout until its scheduled qualification completes.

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
