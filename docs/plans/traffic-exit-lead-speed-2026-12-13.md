# Traffic exit: lead-speed constraint correction

Status: active design candidate on `codex/exit-traffic-coordination-20261213`, isolated from qualified source `0db732a` / publication `e7539c3`. The user authorized completing the traffic-exit goal. B05 remains active until its required evidence passes; B06 follows it.

## Demonstrated mechanism

Native radar and `ForwardRadarSensor` define positive range rate as closing. ACC already estimates lead speed as `max(0, ego_speed - range_rate)`. The live velocity-profile constraint, private motion predictor and production-chain lane-change harness instead used ego plus rate. For ego 6 m/s following a pulling-away 8 m/s lead, this injects a fictitious 4 m/s lead constraint. It can brake unnecessarily, clear the yielding proposal under the apparent normal constraint and disrupt gap matching.

All three consumers now reuse the existing ACC output's physical lead-speed estimate. Controller laws/gains, speed limits, safety/error/source/freshness/uncertainty/comfort/scoring bars, 50 ms forecast grid and CNN stay unchanged. This shared longitudinal correction requires the existing full code checks, fresh independent producer qualification and affected live controls. It is not just a path-size or threshold adjustment.

Live admission now omits an unused recovery rollout only after the complete primary departure assessment is blocked. A passing departure still computes and requires independent recovery. Diagnostic callers retain both branches. A same-source saved-frame microbenchmark falls from about 88 ms to 44–45 ms for a blocked candidate with identical primary results; it does not establish live command delivery. The corrected saved-state forecast remains blocked, so no offline maneuver pass is claimed. New live state evolution must be tested.

## Prospective sequence

1. Preserve prior qualified source, all failed captures, packets and source bundles. Run affected tests, full Python, isolated timing and scoring/comfort; publish source and exact-head CI.
2. Freeze a first prospective six-cell holdout: yield-behind 120 s, available-gap 90 s and braking-follow 120 s, each awake/asleep, same world, policy, domain, minimum counts/horizons and physical gates. Add all seven previous new captures to development exclusions. A functional failure is retained without an unchanged retry.
3. Use a new private player and exact distinct backup, unchanged native dependency hashes, no implicit build and the dedicated guarded SSD destination. Reverify UUID, complete-output reservation, both 15 GiB floors and display conditions. Acquire sequentially with no heavy analysis/UI activity alongside captures.
4. Only after the new independent model receipt passes, freeze enabled/off identical-world comparisons and start with awake enabled. Require exactly one commit, physical exit, independently reproduced source-bound admission, existing confirmation and a commit before the original navigation entry window. Grade before more capture.
5. Once positive driving works, complete relevant comparisons, refusal, evolving/fast rear and own-lane follower threats, genuinely exercised recovery, available-gap/no-request and affected longitudinal controls in both regimes. Preserve every physical/source/uncertainty/delivery/comfort/scoring limit.
6. Freeze the stable implementation and complete the applicable full release campaign separately overnight, accounting for the protected existing jobs. Routine maintenance is not full qualification.

The [parent continuation plan](exit-coordination-next-2026-12-13.md) and [B05 contract](exit-coordination-2026-12-10.md) still define completion. No production promotion or on-ramp execution follows from code tests or one positive alone. Simulator rear/side traffic and ideal GNSS/map station remain explicit assistance.
