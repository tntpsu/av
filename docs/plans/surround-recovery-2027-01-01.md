# Tracking full-size vehicles after sensor loss

**January 1, 2027 · Private Unity Edit Mode and offline replay**

At 300 ms after all sensors returned, the [revised fusion observer](../../perception/surround_fusion.py) had confirmed 578 of 788 recently tracked vehicle cases, up from 504. Changing the side cameras also increased simultaneous front and side detections on both roads. Continuous identity through close passes remains a separate problem. Both experiments are opt-in and have no effect on the frozen B05 candidate, its display requirements or its schedule.

## Vehicle geometry changes the result

The earlier [passing fixture](pass-reacquisition-2027-01-01.md) instantiated the ego visual outside its parent. The detached mesh measured just 1.146 m long, 1.001 m wide and 1.133 m tall. It occupied too little of the neighboring lane and obscured far fewer pixels. Treat prior vehicle results on that fixture as historical measurements of undersized cars.

The [scaled fixtures](../../tools/benchmarks/MovingCameraCLI.cs) center each vehicle in road axes before scaling, ground the tires and verify all five meshes within 1 mm. The footprint follows the [synthetic radar body](../../training/surround_sensor.py) at 4.43 × 1.80 m. Height follows the regular [traffic actor](../../unity/AVSimulation/Assets/Scripts/LeadVehicle.cs) at 1.50 m. That actor separately declares a 4.50 × 2.00 m box. No change was made to normal traffic or ego geometry.

The initial circular clearance check flagged adjacent full-size cars. The new review checks oriented rectangles for all pairs including ego at each 10 Hz geometry sample. No sampled footprints intersected. The prior circular check remains in the earlier review. Radar still approximates occlusion using axis-aligned extents. The graphics camera uses actual mesh silhouettes.

Each road has a straight pass, two curved passes with similar cars and an empty scene. The eight 12-second scenes reuse the earlier scripted movements. On each road the two occluded followers dropped below half visibility on 27 and 13 rear exposures, previously four to six. Minimum visibility fell to 7.4% and 9.7% of the unobstructed target. The prior history observer reconnected **zero of 40** occluded followers at this scale in the final noisy trials. Its earlier 19 of 40 result cannot be carried forward.

## Matching side views to the front

The [RGB comparison](../../tools/benchmarks/reacquisition_images.py) holds the front and rear exposures, detector, scene, clock and simulated radar fixed. The revised side view keeps the wider lens's vertical field and center pixel scale. It adds 160 horizontal pixels and turns six degrees toward the front. This costs 50% more pixels on each side. Integrated timing and memory remain unmeasured.

| Side cameras | Front and side | Rear and side | Any view ahead | Any view behind | Strict handoffs |
|---|---:|---:|---:|---:|---:|
| 320 × 240, 75° yaw, 84.93° vertical | 171 | 23 | 1,491/1,630 | 1,699/1,970 | 0/140 |
| 320 × 240, 92° yaw, 112° vertical | 144 | 111 | 1,490/1,630 | 1,700/1,970 | 75/140 |
| 480 × 240, 86° yaw, 112° vertical | 250 | 123 | 1,487/1,630 | 1,698/1,970 | 75/140 |

Overlap counts the same vehicle independently confirmed in both views at one 10 Hz decision, with staggered capture times. Count each physical scene only once. Front overlap rose from 72 to 128 on the exit road and 72 to 122 on the other highway. The combined gain came with five fewer any-view matches. Strict handoffs require one verified history across all radar-supported rear and side observations. Fourteen passes were repeated across ten radar noise patterns. Greater overlap alone did not resolve those identity losses.

## What counts as recovery

The [paired review](../../tools/benchmarks/recovery_study.py) removes all four cameras and all three simulated radars for 1, 1.5, 2 or 3 seconds. Loss starts at 3.2 through 6.8 seconds in 400 ms increments, one onset per noise draw. It suppresses images by exposure and receipt so a delayed frame cannot cross the boundary. Each duration covers 300 vehicle cases across six five-car scenes with ten radar draws, plus both empty controls. Of these, 197 had confirmed support within the previous 300 ms. These are repeated scenarios, not independent drives.

Both arms use the same revised cameras. Both retain the 100 ms image freshness limit, 300 ms image hold, 500 ms radar expiry, geometry gates and existing independent confirmation filters. After at least ten consecutive empty decisions, the new observer can use a unique initial image and radar pairing to corroborate the next decision. A tentative match alone produces nothing. A fresh, confirmed track on both sensors must match the same pair again. Conflicting or overlapping candidates, missing measurements and clock gaps interrupt corroboration. The observer checks for staggered returns for 500 ms and preserves every existing fused bearing.

The clock starts at the first restored radar exposure, including 90 ms delivery delay. The earliest full report moves from 290 to 190 ms. Scoring requires an observed radar track and fused position within 2 m of the same target, plus every supporting image matched to that target at box IoU ≥ 0.5. Simulator keys and instance masks enter only the evaluator. The radar generator receives geometry separately. Recovery establishes a new track. No pre-outage ID is inferred from motion through the blind interval.

| Total loss | Recent by 200 ms | Recent by 300 ms | Recent by 500 ms | Recent by 1 s | All by 1 s |
|---|---:|---:|---:|---:|---:|
| 1 s | 0 → 143 | 141 → 163 | 165 → 173 | 177 → 180 | 213 → 217 |
| 1.5 s | 0 → 132 | 131 → 148 | 158 → 160 | 165 → 166 | 209 → 212 |
| 2 s | 0 → 126 | 122 → 139 | 146 → 152 | 152 → 155 | 197 → 201 |
| 3 s | 0 → 112 | 110 → 128 | 134 → 139 | 138 → 139 | 182 → 185 |
| Combined | 0 → 513 | 504 → 578 | 603 → 624 | 632 → 640 | 801 → 815 |

Across all 1,200 cases, 610 returned sooner, 191 at the same time, 14 more returned within one second and 385 remained unconfirmed at one second. No measured return got slower. In 563 of the earlier cases the gain was one 100 ms decision. The missing cases include vehicles that remained hidden or outside sensor coverage.

The revised observer produced no fused reports or history labels during 6,000 blind decisions. No expired IDs were reused. All 5,509 fused reports in the first second after restoration matched the grader. The paired full episodes showed zero wrong or unverified identity reports, wrong-car reassignments or reports on empty roads. These are finite fixture checks. History gaps increased from 1,695 to 1,711 and label changes from 893 to 901 as earlier reports sometimes disappeared again. Strict handoffs with outages rose from 57 to 60 of 560. Some passes happened outside the outage.

## Next checks and evidence

Measure sustained recovery after first confirmation, especially for closely spaced lookalikes. Test vehicles of different sizes, order reversals, stronger curves and staggered sensor restoration. Repeat distant recall with full-size cars and measure live compute costs before integration. Keep the [qualification and learning datasets](surround-perception-tracking-2026-12-31.md) separate.

The [runbook](../SCRIPT_RUNBOOK.md#full-size-traffic-and-synchronized-outages) records the two private map modes. Development draws 510–519 included an earlier version limited to the first returning pair. The table uses fresh radar draws 610–619 on the same fixed RGB. The detector SHA-256 was `dc3ed51e65846eb342c770a06b417661e0d07e290c2fe7e0fc0abe4120cf3537`. The following SHA-256 digests identify the local inventories containing input, source and result hashes.

| Inventory | Exit road | Three-lane highway |
|---|---|---|
| Paired images and detections | `575a48be9ba225cbacaaa5b705e20e29b826a1c97bce99b3bd9a48ab7200972c` | `efbf8aa7b0b5bf93c52c15df6d2da8e45ebfac441c2b1d75374b9423bb4488a8` |
| Recovery review | `ed583ff29360e61598c1668e5cc5faa5cd2c558f845e119eea65801694236ee3` | `745930cb3a6d054894feaada86004a9f4cddc198e1ac680af3f34619677f6bef` |
