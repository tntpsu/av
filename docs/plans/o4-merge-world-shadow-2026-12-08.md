# O4 merge world observations and shadow replay

**Last updated:** 2026-12-08 16:05 EST — local development acceptance passes; publication/exact-head CI is the remaining gate.

## Goal and completion criteria

Turn source-bound world observations on separate ramp/mainline roads into the existing adviser's common station frame, and preserve enough input evidence to reproduce every shadow decision. Complete this component with independent projection checks, useful positive advice, fail-closed negative cases, an HDF5 round trip and tamper detection, relevant regressions, documentation, commits/push and exact-head CI. Keep draft PR #6 and the original frozen exit checkout separate. This component has no command authority or native merge qualification.

The native producer does not yet provide full actor identity/body/world snapshots: nearest-gap lane tables cannot establish this contract. Implement the consumer and replay boundary now. Connecting a qualified Unity producer and admitted camera/own-state uncertainties remains the next integration gate; do not manufacture a live test from synthetic packets or silently fall back to nearest-gap arrays.

## Ownership and supported scope

- Reuse `RoadNetwork` for unique finite-window projection and its existing map hash. Preserve the declared road/lane identity; a nearest road cannot resolve overlapping charts. Validate full ground-plane body footprints against their declared lane.
- Bind one immutable actor batch and own observation to the original vehicle physics-clock epoch, Unity frame and monotonically increasing batch identity. Preserve stale/future/duplicate/conflicting source behavior. A later evaluation time does not refresh the input epoch.
- Require explicit complete observation coverage of both the source ramp and target lane, persistent unique actor IDs and finite body extents/velocity/heading. Only declared simulator assistance is supported in this prototype. Origin metadata explicitly distinguishes synthetic fixtures from unqualified native packets; neither establishes acquisition qualification.
- Record projection of station, lateral offset and world velocity with the analytic Frenet scale. Independently check these coordinates/derivatives against finite differences, including rotated/translated and curved maps.
- Advisory planning is limited to a uniform straight common corridor with adjacent ramp/target lane centers and sufficient mapped support for the complete maneuver. Verify geometry across the declared source/target intervals. Curved, tapering, opposite-direction, straddling or ambiguous inputs are unavailable rather than approximated as parallel traffic.
- The first world-input boundary requires explicitly zero declared uncertainty. Nonzero position/speed/heading uncertainty is unavailable to the adviser, never discarded or reported as qualified camera evidence. Interval/covariance-aware prediction is a subsequent gate before admitted camera state can drive merging. This restriction does not change the released mainline perception source.
- An observed actor anywhere in the supported source-ramp interval prevents an empty-approach claim. This conservative shadow adapter does not replace the production front-traffic/speed owner or qualify source-lane return safety.
- Require explicit advisory corridor permission. The ramp and target must join outer neighboring road edges; mapped no-cross areas veto either edge across the full maneuver interval including half-body padding. This declaration is still synthetic planning permission, not a qualified native crossing authorization.
- Call `MergeGapPlanner` only for proposals. Do not supply executor receipts, change controls, alter the active orchestrator/bridge/recorder/defaults, or add a second speed/steering owner.
- Store original packets and recomputable advisory rows in a new explicit shadow HDF5 artifact. The file is not a native drive recording. Verify source/track/config hashes, row alignment and exact replay; changing an input, output, timestamp or contract must fail verification. Existing drive schemas and PhilViz readers remain unchanged in this component.

## Fixed development acceptance

Use a connected map with an actually adjacent parallel ramp followed by an explicit joining bend, rather than the old contract fixture's overlapping straight ramp. Check useful clear-gap and slower-flow proposals, unsafe follower/occupied target refusal, occupied source refusal, missing rear/source coverage, stale/future clock, duplicate/conflicting epoch, wrong map/road/lane and malformed bodies. Include heading/lateral-motion and nonzero-uncertainty refusals. Apply rigid world transforms as independent controls. Preserve every failed attempt.

Run affected projection/topology, world-shadow, existing adviser/scenario, physics-clock and route-intent tests during design. No native display acquisition is part of this component. Keep all existing speed, freshness, safety, comfort and scoring limits. Use at most four reviewed implementation candidates for the fixed replay acceptance, stopping after the first final reviewed pass; broaden only on a concrete contract or dependency failure.

## Integration sequence after this component

1. Finish and publish tonight's frozen exit qualification independently.
2. Add and independently qualify a native all-actor world/body/identity snapshot and coverage producer at its actual capture epoch. Match map and loaded-track identity end to end; qualify no-actor and omitted-actor coverage, moving body anchors and serialization.
3. Carry admitted camera/own-state uncertainty through common-frame planning without privileged lateral repair; retain the production front-traffic speed owner. Bind the consumer to passive runtime/HDF5/PhilViz shadow output and prove all-writer noninterference.
4. Define late-hazard handling and physical pavement/stop/merge grading, then enable an opt-in merge executor through the existing speed and lane-change owners. Run targeted native development in both display regimes.
5. Freeze a candidate and qualify the registered merge cases plus affected original-road controls, default/rollback and exact-head CI before any release.

The end goal remains a physically completed simulated merge into the intended mainline lane, with valid traffic/speed matching and qualified refusal/holding/abort behavior. Source projection and shadow replay are prerequisites, not physical completion evidence.

Contract clarification after the first passing development pack: make the existing synthetic corridor permission explicit (`geometry.permitted=true`), add mapped no-cross vetoes and full-body longitudinal padding, and retain the first report. Scene geometry, actor states, expected input-case outcomes and existing speed/safety/freshness thresholds are unchanged.


## Development evidence

The final source passes **394 focused tests**, including **61 new world-input/replay checks**, all existing adviser/scenario tests and affected geometry/topology/physics-clock/route/lane-change/velocity-profile suites. All **16 fixed input cases** pass. Each case has its own replay-verified HDF5 file, plus a four-row ordered stream (17 files total). The CLI verifies the ordered stream and refuses an existing output directory with exit status 2. Final sources/configuration/runtime versions and every original input are pinned; the canonical report records trace hashes and retained attempts.

Independent controls cover three rigid world rotations/translations, curved Frenet velocity derivatives, distinct source membership versus target coordinates, overlap/bend/short-corridor refusals, mapped no-cross areas including the vehicle nose beyond the center window, explicit denied permission, body identity/dimensions, source age, unsupported motion/uncertainty, and seven artifact tamper modes.

Initial replay tests exposed two representation errors: an HDF5 NumPy scalar was rejected as an external timestamp, and JSON lists differed from the in-memory tuple representation. Normalize only at the storage boundary and compare canonical serialized outputs; external observation typing stays strict. Later denial coverage exposed a development helper that replaced explicit `false` permission with its default `true`; the world consumer now forwards that field explicitly. Both failures and three acceptance reports are retained. The final source passes every affected check; no gain, speed or safety threshold changed.

All 1,160 frozen exit inputs and 14 pre-existing files still match their saved hashes. The original checkout stays at `832022f`; this component changes no active orchestrator, bridge, existing recorder, controller, neural model or Unity source. Exact-reviewed-head CI is recorded on draft PR #6 rather than inferred from these local results.

Follow-up: the native observation/current-camera component now passes four mainline source controls; see [its contract and evidence](o4-native-camera-merge-shadow-2026-12-08.md). Passive runtime integration remains next. Its isolated design can proceed while the frozen exit candidate waits. Admitted camera uncertainty and native coverage/body/clock qualification must pass before this consumer can inform an active merge; physical completion remains a later independently graded gate.
