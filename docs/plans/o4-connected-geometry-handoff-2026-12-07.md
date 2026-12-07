# O4 connected geometry and candidate road-frame handoff

This implements slice 2a of the [exit/merge plan](o4-exits-onramps-master-plan-2026-12-06.md), following [passive topology/intent](o4-topology-route-intent-2026-12-07.md). It supplies connected map coordinates, an inspection/export path and an uncertainty-preserving **candidate** estimator handoff. Normal driving remains on the qualified camera-led source. Actual junction rendering, road-membership recognition and exit/merge execution remain open.

## Connected map geometry

`av_stack/road_network.py` consumes the existing track YAML and `RoadTopology`. The root reuses root `segments`, `start_x/y/z`, `offset_x/y/z` and `start_heading_deg`. Coordinates match `TrackBuilder`: X right, Y up, Z forward, heading right-positive from +Z. Station is analytic plan-view arc length; sampled surface distance is the cumulative 3D chord length and is recorded separately. The first version accepts flat explicit straight/arc roads. Grades, templates, loop connectors and disconnected road placement are rejected rather than approximated silently.

A connection anchors its **lane centers and lane tangents**, including lane-width transition derivatives. A deterministic rigid placement solves either forward from a known source road or backward from a known destination road. Every additional/repeated connection must agree with the resolved position and tangent. A cycle cannot silently move an already placed road. Roads, segments and placements are immutable; the track remains the map source.

Position, tangent and lane curvature are separate seam checks. A tangent-continuous join does not imply continuous curvature or a feasible control path. Reports expose curvature jumps and always retain `branch_control_supported: false`. The previous passive L2 declaration has a curvature jump at its exit anchor; this tool reports that limitation without changing that scenario. The new `tests/fixtures/o4_road_network_geometry.yml` is a geometry contract fixture, not a qualified driving scenario.

Projection requires an explicit road-local station window and a unique perpendicular foot. It rejects clamped points with longitudinal residual, ambiguous repeated/intersecting geometry and folded Frenet charts. The same existing 1e-8 m section-join roundoff convention applies at numeric endpoints; this is not a physical error, freshness or scoring allowance. Open endpoints do not wrap to road starts.

`NetworkLaneMap` adapts uniform, equal-width centered roads to the current pixel fitter, using the resolved analytic frame and sampled paint geometry. Variable-width topology can be inspected, but unsupported camera-map layouts remain rejected. A map connection does not establish which road the camera observes.

## Candidate handoff and covariance

`perception/road_handoff.py` requires a `StationUncertainty` at the observer's **existing exact native epoch and source road**. It declares the station source/model and a full joint covariance ordered `[station, lateral offset right, world body yaw right, body lateral velocity left]`. Positive station variance is mandatory. The observer's existing statistical marginal and its cross terms cannot be replaced with smaller values. Missing station uncertainty is not zero uncertainty.

The state reconstructs an estimated world point from source station and estimated lateral offset, projects it into the connected destination chart, and transforms the complete covariance with an analytic Jacobian. Body/world heading and body-frame lateral velocity retain their physical meaning. Existing calibrated position/body/course uncertainty floors enter a positive-semidefinite covariance envelope **before** the transform; station uncertainty must combine with them instead of hiding behind a later scalar maximum. All original correlations are retained. This is a local first-order covariance transform, not a global nonlinear coverage certificate.

The supplied source/destination windows must contain the declared connection anchors. Three-sigma station support must remain in each smooth chart, and lateral support cannot include a folded chart. Stale, unaligned, foreign or unsupported states fail transactionally. The active observer, raw source evidence, source covariance and sensor history remain untouched. No spawn-lane prior, perfect lateral position, absolute yaw truth or retimed sensor/image is used.

`prepare_handoff` returns a separate observer candidate plus the transformed **full** joint covariance/Jacobian and an immutable preparation receipt. The original accepted image retains its road, association, epoch and frame ID. A separate active chart association tracks the destination; this avoids rewriting past camera evidence. The new candidate is unavailable until a genuinely new destination image passes the existing innovation and freshness checks. Duplicate images and chart changes do not renew the original image's deadline.

`prepare_camera_handoff` also requires the actual own-sensor anchor at that epoch. Its map station changes chart while its real clock/frame/speed/gyro/wheel/gravity values are preserved. Older original-road samples retain their provenance and support only the recent gyro envelope; they cannot become destination localization anchors or future sensor readings. Destination paint IDs begin unknown and are populated only by a fresh accepted fit.

Even after that fit, the candidate's controller source remains `camera_lane_unavailable` with `branch_handoff_station_propagation_not_qualified`. The current three-state observer does not qualify propagation/conditioning of longitudinal uncertainty on branch charts. There is no flag that promotes this candidate into the live stack. Resetting it cannot remove the block. The receipt explicitly sets road-membership/frame verification and maneuver/command authority to false; a coordinate transfer is not route completion.

## Tooling and native contract

`python tools/analyze/analyze_road_network.py TRACK --json` reports geometry validity and seam continuity. `--export NEW.json` emits resolved geometry; `--preview NEW.png` (or SVG) produces a map illustration. `--spacing` controls preview/export sampling, not a controller gain or qualification allowance. Existing outputs are never overwritten. PASS means the geometry contract passed, not that the road is drivable or perception-qualified.

The payload uses `road_network_geometry_v1`, canonical parsed-track and original YAML-byte SHA256 fingerprints, immutable resolved points, analytic plan stations, sampled surface stations, lane cross-sections and seam reports. `RoadNetworkGeometry.cs` is a read-only Unity consumer. Loading a file requires its expected artifact checksum and originating track-file checksum. It rejects wrong sources, control-authoritative payloads, invalid sample arrays and inconsistent surface distances. Its plan-station query linearly interpolates transported samples and preserves exact bounded endpoints. Sampling and Unity float precision still need accounting before any future control use. It does not alter `RoadGenerator`, draw junction paint, move a car or select a route.

## Remaining before exit steering

1. Render shared junction pavement, paint and no-cross/gore regions from this geometry, with boundary ownership and an independent crossing yardstick. Register intended exit, stay-mainline, blocked/late exit, curve, paint-loss and follower-abort cases before implementation/qualification.
2. Qualify a longitudinal localization covariance model and its propagation/conditioning with lane-state cross terms. Native own/localization clocks and all existing uncertainty/freshness allocations remain unchanged.
3. Compare destination and competing-road pixel hypotheses. Resolve genuine road membership from observed evidence; keep ambiguous/missing paint unavailable. Coordinate choice alone must not set route completion.
4. Integrate the qualified reference through the existing camera/inter-frame writers and lane-change path owner, then run registered exits in both display regimes before merges. Rear/side traffic remains explicitly assisted until actual surround detection/tracking is qualified.

The prior left-lane fixture's SignalIntegrity failure remains unqualified and tracked independently. No neural weights, gains, speed policy, scoring floor or freshness deadline changed in this slice.

## Verification — 2026-12-07 15:13 EST

Full regression: 7,007 passed, 16 skipped and 8 expected failures. Final geometry/handoff checks: 40 passed; compatibility checks: 105 passed; integration: 14 passed; timing: 4 passed plus the existing XPASS. All 21 Unity EditMode tests and the player build passed.

All 11 synthetic normal camera/inter-frame comparisons produced exactly the same commands, feedback, observer means and covariances as the prior commit. Three fixed Gaussian cases, with 200,000 samples each, passed the preregistered componentwise 99.7% coverage, 1% sigma and 1% normalized bias checks. Minimum observed three-sigma coverage was 99.7095%. These are mathematical checks, not real perception/localization calibration. The first covariance run stopped on the inconsistent floating endpoint bound; its result is preserved, and the seed and statistical gates were unchanged. Canonical report: `data/reports/o4_road_geometry_handoff_2026-12-07.json`.
