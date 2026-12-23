# B12 — Higher-speed highway driving

Status: PLANNED, separately requested by the user on December 23, 2026. B05 coordinated exits at the existing speeds remains the active milestone. B06 on-ramps retains its previously agreed next position; recording B12 does not start a second implementation campaign or make higher speed a prerequisite for finishing B05.

## End goal

Extend the supported simulator driving-speed envelope above the current C31 laboratory ceiling of 13 m/s (about 29 mph), with demonstrated perception, prediction, control and recovery at each declared speed band. That ceiling is a bound of the current exit-response setup, not a claim that every existing road or maneuver is qualified up to it.

Choose the target speed bands and supported roads before implementation or acquisition. No new target or maximum is selected by this planning entry. The current C31 traffic has 9 m/s base preferences and bounded reactive motion; a higher-speed claim needs its own matching actor, native-vehicle and prediction domain.

## Entry and completion criteria

1. Preserve the completed B05 source, receipts and operating conditions. Use a separate candidate for a larger speed envelope; existing C31 receipts cannot authorize a changed numerical or physical domain.
2. Establish the actual steering/braking response, available camera/traffic-observation distance, timestamp alignment and sensor-to-command latency at the proposed speeds. Account for visibility and stopping distance, not just computation throughput or average rendering fps.
3. Check lane keeping on the selected curves/grades, following and lead braking, lane-change feasibility and faster followers, refusal/recovery, and delayed or unavailable observations. Keep the existing relevant physical, source, uncertainty, comfort and scoring contracts. Register any additional speed-specific limits prospectively.
4. Use affected harness checks and focused live cases during design, including representative controls and applicable awake/asleep timing conditions. Examine jitter and observation age as well as mean rates. The existing test contracts remain in force; this plan does not reclassify any earlier result.
5. Freeze the stable candidate and complete the separately registered broader speed qualification, required independent prediction evidence, default/rollback checks, publication and exact-source CI. Honor the existing overnight windows, 8 a.m. capture cutoff, shared host ownership and storage reservations.

Complete B12 only when its registered speed bands and conditions have original passing evidence and its applicable release requirements are met. Report the resulting bounded envelope; one faster clip or a faster component benchmark does not qualify it. Declared simulator rear/side assistance remains explicit unless a separate sensing milestone replaces it.

## Relationship to the current exit work

Recent computation and native-render improvements are useful foundations for future testing, but they have not established a higher-speed driving capability. Current B05 speeds, model/native bounds and acceptance criteria remain unchanged. Finish the [coordinated-exit contract](exit-coordination-2026-12-10.md) first; see the [capability roadmap](../agent/capability_roadmap.md) for sequencing.
