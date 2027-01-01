# AV capability dashboard

Snapshot · January 1, 2027 · Unity simulation

[Interactive view](capability_dashboard.html) · [Behavior roadmap](capability_roadmap.md) · [Validation policy](testing.md)

## B05 · Coordinated traffic exits

Finish exits at current speeds before physical on-ramp merges. Higher speeds remain a separate milestone.

C38 is queued for four display-on design drives. The 24 independent cases depend on all four passing. Exit, recovery and release checks follow. The prior C37 close-ahead failure stays recorded.

The frozen 67ad246b candidate uses simulated traffic observations. Offline tracking has no control over steering or gap decisions.

## Offline results

| Measure | Reference | Result | Meaning | Evidence |
| --- | --- | --- | --- | --- |
| Front and side overlap | 144 | 250 | Confirmed observations of the same car in both views. Rear and side overlap also rose from 111 to 123. | [Camera layouts](../plans/surround-recovery-2027-01-01.md#matching-side-views-to-the-front) |
| Recovery within 300 ms | 64.0% | 73.4% | 504 to 578 of 788 recently tracked vehicle cases after 1–3 seconds of total loss. Each returning vehicle gets a fresh ID. | [Outage replay](../plans/surround-recovery-2027-01-01.md#what-counts-as-recovery) |
| Verified changes in order | 88/140 | 123/140 | Software alone reached 93. The larger gain required wider simulated radar coverage. Ten fresh radar noise patterns per encounter. | [Curved passes](../plans/curved-pass-overlap-2027-01-01.md#fresh-noise-on-the-same-footage) |

## Capability register

| ID | Group | Capability | Status | Evidence and limits | Next step | Source |
| --- | --- | --- | --- | --- | --- | --- |
| B01 | Driving | Lane following | Qualified baseline | Camera-led feedback on 39 registered cases in both display states. Maps still assist planning and localization. | Recheck shared steering changes against that scope. | [Lane release](../plans/perception-lane-feedback-integration-report-2026-12-06.md) |
| B02 | Driving | Cruise and following | Baseline | Adaptive cruise and longitudinal controls have scenario coverage. | Validate speed response throughout coordinated maneuvers. | [Roadmap](capability_roadmap.md#behavior-families) |
| B03 | Driving | Lane changes | Assisted | Adjacent lane changes and recovery use simulated side and rear observations. | Validate gap decisions with measured tracks and missing coverage. | [Sensing plan](../plans/surround-perception-tracking-2026-12-31.md) |
| B04 | Driving | Exit lane and branch | Targeted | Two dense exits passed on C23. This evidence belongs to the earlier source. | Repeat physical exits and safe misses on the current candidate. | [Exit drives](../plans/traffic-exit-c23-outcome-2026-12-16.md) |
| B05 | Driving | Coordinated traffic exits | In progress | C38 queued after a command attribution failure. Prior passes do not transfer. | Verify departure and return, independent cases, real follower risk, multi-lane and curved exits. | [Qualification plan](../plans/c31-display-on-qualification-2026-12-26.md) |
| B06 | Driving | On-ramp merges | Planned next | 12 of 12 advisory scenarios met expectations using simulated traffic. Physical execution remains open. | Finish B05, then test gap matching, merging, holding and aborting. | [Merge plan](../plans/b06-onramp-preparation-2026-12-31.md) |
| B07 | Driving | Whole highway journey | Planned | Entry, cruise, lane choice and exit each need compatible evidence. | Combine a qualified merge and exit on a single route. | [Roadmap](capability_roadmap.md#behavior-families) |
| B08 | Driving | Complex traffic | Planned | Fixed-lane traffic leaves cut-ins, obstructions and stop-and-go interactions open. | Add lateral actor motion and interaction tests. | [Roadmap](capability_roadmap.md#behavior-families) |
| B09 | Driving | Degraded operation | Partial | Some source losses trigger stops or refusals. General recovery remains open. | Exercise sensor loss during a maneuver and verify safe recovery. | [Roadmap](capability_roadmap.md#behavior-families) |
| B10 | Driving | Intersections | Proposed | No evidence for urban priority, signals or crossing conflicts. | Define right-of-way and vulnerable road user tests. | [Roadmap](capability_roadmap.md#behavior-families) |
| B11 | Driving | Parking and reversing | Proposed | Near-field coverage and reversing remain unproven. | Define obstacle coverage and low-speed maneuver tests. | [Roadmap](capability_roadmap.md#behavior-families) |
| B12 | Driving | Higher speeds | Deferred | Current-speed tests provide no higher-speed qualification. | Set separate timing, stopping, perception and recovery requirements. | [Scope](../plans/b06-onramp-preparation-2026-12-31.md) |
| P01 | Perception | Multi-camera compute | On hold | Front p99 reached 28.05 ms in the stationary four-view lab. Exact frame agreement remains open. | Measure moving traffic, recording and the larger rear camera together before Stage 2. | [Benchmark](../plans/standalone-lane-pipeline-2027-01-01.md) |
| P02 | Perception | Moving lane fitting | Offline | On the exit road, p95 fitting error fell from 4.47 to 4.19 px. Worst error stayed at 17.21 px. | Review the curve regression and tail errors on new roads. | [Lane fits](../plans/moving-camera-study-2027-01-01.md) |
| P03 | Perception | Rear vehicle detection | Offline | The 640 × 480 rear camera confirmed 408 of 418 distant observations on the earlier undersized fixture. | Repeat distant recall on correctly sized vehicles with varied shapes. | [Rear study](../plans/rear-camera-fusion-2027-01-01.md) |
| P04 | Perception | Camera and radar tracking | Offline | On the hardest bend, verified changes rose from 0 to 5 of 40 with software and 30 with wider simulated radar. Interruptions increased. | Investigate the 11 remaining changes with adequate measurements but unstable identities. Test varied vehicle sizes and speeds. | [Coverage study](../plans/curved-pass-overlap-2027-01-01.md) |
| L01 | Learning | Event capture and replay | Offline | 87 indexed events from ten development recordings. Qualification evidence is excluded. | Add diverse interactions and keep whole worlds separate by split. | [Replay study](../plans/b05-event-learning-2026-12-31.md) |
| L02 | Learning | Traffic prediction | Offline | Five-second mean error fell from 3.259 m for math to 3.111 m for v2. Fast rear approaches remain underestimated. | Retain math in driving. Evaluate incomplete sensor histories before v3. | [Forecast study](../plans/b05-traffic-forecast-v2-2026-12-31.md) |

Review the evidence at each milestone. Change this snapshot and refresh the [interactive view](capability_dashboard.html) using the [runbook](../SCRIPT_RUNBOOK.md#capability-dashboard). No status here starts a capture or promotes a model.
