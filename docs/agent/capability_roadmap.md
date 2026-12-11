# Driving behaviors and capability roadmap

Updated 2026-12-11. This is the maintained behavior-to-capability index under the [outcome roadmap](roadmap.md). The user's current order is **complete exit coordination, then on-ramp merging**. Proposed later families are planning options, not active work or qualified capabilities.

## How work is selected

A behavior is an observable driving outcome. A capability supplies the information, prediction, decision or control needed to perform it. A scenario tests a behavior under a declared combination of road, traffic, visibility and failure conditions. Keep these three levels distinct: passing many scenarios or adding diagnostics does not by itself unlock a new behavior.

Each implementation task names a behavior below, a missing capability, its supported conditions, a measurable completion gate and the evidence that will establish it. Reuse shared capabilities across exits and merges. Add a rule only for a named hazard or capability boundary with an owner and release condition. Keep source-validity, physical safety, comfort, score and uncertainty gates in their existing contracts.

Status means: **qualified** for an exact tested source/condition set; **targeted** for focused development evidence; **foundation** for implemented research/advice without executed-behavior qualification; **planned** for future work. Earlier qualification does not transfer automatically to changed executable code. The current exit-traffic branch still requires its applicable broad release qualification.

## Behavior families

| ID | Observable behavior | Shared capabilities needed | Current evidence / remaining gate | Order |
| --- | --- | --- | --- | --- |
| B01 | Follow a lane through supported curves, grades and rolling starts | Camera lane/pose estimate and uncertainty; route geometry; continuous reference; lateral control and source handling | Camera-led highway feedback qualified on its registered baseline and conditions; see [perception release](../plans/perception-lane-feedback-integration-report-2026-12-06.md). Later shared-writer changes require requalification. | Existing baseline / regression |
| B02 | Cruise, obey limits, follow, slow, stop and resume behind traffic | Own speed/state; front observations; ACC and final speed ownership; longitudinal response and comfort | Existing ACC/scenario suites and measured controller/plant evidence. The coordinated maneuver's actual future speed response still needs explicit validation. This is not unrestricted traffic qualification. | Existing baseline; prediction dependency now |
| B03 | Choose and execute an adjacent lane change, or refuse/recover | Current side/rear coverage; gap/safety model; path/time/control feasibility; confirmation and reachable recovery | Existing lane-change planner and tests. Rear/side observations remain declared simulator assistance; broader sensing is not established. | Existing baseline / shared owner |
| B04 | Reach an exit lane, follow the branch, or safely miss the exit | Topology/permissions/deadline; camera chart continuity; lane sequence; continuous path and all writers | Earlier physical exit baseline qualified; heavy traffic/yielding have targeted evidence. Current branch release and timely coordination are pending. | **Active: exit coordination** |
| B05 | Yield behind a blocking car and use a suitable exit opportunity without unnecessary waiting | B02/B03/B04 plus common ego/traffic prediction, changing speeds, uncertainty and continuation/recovery assessment | Yield-behind targeted drives pass. Diagnostics, reference assessment and private actual-motion observations are implemented; the model-observer awake/asleep checks pass. Future bounds, recovery assessment and live coordinated admission remain unqualified. | **Finish before on-ramps** |
| B06 | Approach an on-ramp, match a gap, merge, hold or abandon safely | Shared coordinated prediction; source/target coverage; map merge window; safe holding/abort and physical executor | Advisory/source foundations on separate PR6. Physical on-ramp execution remains unfinished. Reuse the exit prediction/assessment where appropriate. | **Next after B05** |
| B07 | Complete a highway journey combining entry, lane selection, following and exit | B01–B06; route sequencing; stable arbitration and cancellation; end-to-end evidence | Planned integration outcome after isolated exit/merge milestones. | Proposed next highway milestone |
| B08 | Handle a wider highway interaction set: cut-ins, lane-changing actors, dense stop/go, obstruction response | Persistent actor identity/motion uncertainty; multimodal prediction; supported interaction and recovery models; appropriate sensor coverage | Current fixed-lane IDM assistance does not qualify these broader behaviors. Add one interaction family at a time. | Proposed after the bounded highway sequence |
| B09 | Continue or reach a defined safe condition when perception, traffic evidence or execution degrades | Explicit source/health state, supported stopping/holding/recovery, cancellation and operator visibility | Existing source-unavailable stop/refusal behavior is narrower than general degraded-driving capability. Broader fallback requires its own contract. | Cross-cutting dependency where needed; wider scope proposed |
| B10 | Navigate intersections: priority, signals, turns and pedestrian/cyclist conflicts | Scene/object/agent semantics, right-of-way model, signal/sign perception, urban topology and new interaction/control validation | Not established by highway lane perception or exit tests. Separate future outcome. | Proposed later; user prioritizes |
| B11 | Perform low-speed positioning, parking and reversing | Near-field all-around coverage, free-space/obstacle geometry, reverse control and maneuver/recovery planning | Not established. Separate future outcome. | Proposed later; user prioritizes |

## Reusable capability layers

| Capability | What it supplies | Immediate consumer / gap |
| --- | --- | --- |
| Observation and source validity | Own state, lanes, actor identities, common frame/epochs, coverage and calibrated uncertainty | Preserve existing source gates. Current actor arrays/GT lane table and assisted localization are explicit simulation assistance. |
| Map and route context | Lane connections, boundaries, gore/no-cross areas, speed limits and available road | Existing topology/route owners; retain one geometry source. |
| Ego motion prediction | Actual speed/position response to the same final speed constraints, controller state and actuator history | Private production-owner rollout has native awake/asleep development observations. B05 still needs a qualified envelope and complete admission integration. Requested speed is not actual speed. |
| Traffic motion prediction | Supported evolving actor motion and error growth from current observations | Missing qualified future envelope for B05; never consume future scenario schedules. |
| Common maneuver assessment | One speed/path timeline, full body occupancy, braking effect, time/road/control budgets and continuation/recovery | Actual-motion kernel and opt-in admission/replay are implemented. Independent model qualification, runtime budget and fresh driving/recovery evidence remain. |
| Behavior selection | Useful feasible option, route progress and stability; admission and cancellation | Replace the late navigation-only veto only after the same candidate is adequately assessed. Preserve existing commitment safety owners. |
| Execution and supervision | Existing longitudinal/lateral owners, fresh rechecks, completion, refusal and recovery | Reuse controllers and path writers. No duplicate steering controller. |
| Evidence and release | Registered scenarios, source pins, independent whole-drive grading, display regimes, rollback and CI | Targeted design checks first; complete frozen release campaign separately overnight. |

## Bounded active milestone

The [exit coordination contract](../plans/exit-coordination-2026-12-10.md) owns the finish line, candidate boundaries, validation and release. Stop adding traffic appearance, general actor behaviors, sensors or unrelated rule cleanup to this milestone. Once its required evidence passes, close B05 and move to B06. Do not label a partial observer/replay slice as completed coordinated driving. Both independent model holdouts failed and are retained: producer-range/configuration binding is repaired, but candidate2 misses its future speed-error envelope. Connected cold rolling initialization remains an explicit B09 source gap. The active admission scope uses supported standing camera priming and moving route activation; broader initial-state support needs separate evidence.

Scenario dimensions remain orthogonal: traffic density and acceleration, current/target-lane placement, road geometry/permissions/deadline, camera/source quality, initial state, and execution phase. Register representative combinations and relevant negatives; do not attempt the Cartesian product during design.
