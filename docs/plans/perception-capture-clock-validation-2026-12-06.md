# Selected-camera capture clock: prospective validation

**Prepared:** 2026-12-06, before the first fresh drive. **Scope:** observation provenance only. Controller, CNN weights, speeds and scoring are unchanged. This does not qualify camera-led steering.

New camera rows preserve `capture_unity_time`, `capture_unity_frame_count`, `capture_source_frame_id` and `capture_clock_valid`. The source ID is taken from the same raw response, latest/next JSON response or active packet as the selected image. The recorder binds it to `camera/frame_ids`. Missing/malformed/mismatched metadata is explicitly invalid. The existing camera timestamp remains separate; no epoch offset is guessed.

The strict reader `tools/camera_clock.py` requires the direct fields, checks identities and clock progression against the last valid image, and keeps placeholder-image availability separate. Historical files without these fields remain unsupported. Coherent shadow-packet fields and the unscaled camera timestamp are not substitutes.

Code verification before collection: 45 focused transport/recording checks passed; full regression 6580 passed / 17 skipped / 8 xfailed (155.47 s), separate timing 4 passed + 1 XPASS (4.29 s). An AST comparison verifies that the orchestrator's only changed function is `_record_frame`, and its only changed statement constructs `CameraFrame` from its selected metadata. All steering/planning functions are unchanged.

## Frozen first-attempt cells

| Display | Track | Requested duration |
|---|---|---:|
| awake | highway_65 | 60 s |
| awake | hairpin_15 | 60 s |
| asleep | highway_65 | 60 s |
| asleep | hairpin_15 | 60 s |

All use the normal default refined model 0f248..., full camera recording, existing map/Unity steering and the existing track/default config. Run into a scratch training-recording pool, not the production score/history pool. The runner, assessor, map/config/model and implementation hashes are frozen in `data/reports/perception_capture_clock_plan_2026-12-06.json` and its workspace source plan.

Each first attempt must meet:

- 100% direct metadata validity, source-ID binding, monotonic capture clocks and stored image availability. A missing/invalid frame is retained and fails this instrumentation gate.
- The recorded cadence identifies the intended display state. An asleep cell with a physical display-on event is invalid; no rebucketing.
- At least 95% of requested simulation duration, every scored layer>=95, lane delivery>=99%, measured accuracy/coverage>=95%, zero collisions, emergency stops or invariant-lint FAILs. Warnings remain visible.
- Exact default model/architecture/decoder/map/config/source identity. No checkpoint override or behavioral tuning.

Stop and preserve the first failed/invalid cell. No automatic retries, relaxed thresholds, source mutations or heavy offline work beside a live drive. Keep the nightly window free. Save power/cadence evidence, full results, raw source hashes and every failure. Code/schema changes remain reversible; no controller/source promotion follows from this gate.

Next, use direct capture epochs to audit sensor/image alignment, explicitly convert plan-view/3D map station, and calibrate the shadow observer's uncertainty on fresh evidence. Command epoch/age and maneuver association still require their own proof before estimated feedback activation.

**First-attempt result — 2026-12-06:** all four cells PASS, all 5,163 selected images have valid direct capture provenance, both asleep cells have no physical wake; every layer>=95 and zero collision/e-stop/lint FAIL. Hairpin WARNs remain. See [results and causal geometry follow-up](perception-capture-alignment-report-2026-12-06.md). No criteria were changed after collection.
