# C32 — coordinated preparation across multiple lanes

The end goal is a current-speed simulator exit starting more than one lane away:
prepare the adjacent lane, handle its actual blocker, complete that one path,
reassess the next lane, then physically take the requested exit. Traffic actors
remain continuously present. Safe refusal/recovery remains valid when no supported
complete opportunity exists. B06 on-ramps and B12 higher speeds stay separate.

## Implemented behavior

The final route goal previously reached the response yield/admission directly,
so a0->2 request was rejected by adjacency checks while ordinary mandatory
planning and signaling already chose0->1. C32 shares the adjacent target across
those consumers and exact timing/path. Current-gap/MOBIL safety is evaluated
in the intermediate lane. Completing a hop releases the previous lane's pair
and cap; crossing its divider during an active path does not change that owner.
The next hop keeps the original confirmation and dwell, then requires fresh
qualified full-trajectory timing. No new waiting timer or larger preparation
constant is introduced. Full remaining lane-sequence budget still gates a
multi-hop start. The derived preparation window can stage a next candidate,
while forbidden boundary/missing-budget/late navigation states cannot.

## Validation and qualification sequence

1. Build the behavior in an isolated candidate; preserve the previously frozen
584source/evidence. Done. Focused63unique (62+1) pass including36new cases; affected146 and
staging87pass. Real production software policies/planner are exercised with
explicitly synthetic unit qualification, not a fabricated live receipt.
2. Complete required full Mac/timing/scoring and original exact-tree CI on the
new source. Reuse315native/player evidence only by complete current native-input
equality, currently all211files match. Keep every failed/setup attempt.
3. Prospectively freeze new four awake producer designs and the separate24
independent awake model campaign under the current display-on plan. These
consumer files belong to MODEL_SOURCES; do not give old source credit to C32.
Keep350s drives, full12s bounds, original native/camera/error/body/comfort/scoring
gates, SSD identity/reserve, protected01:30–05:30 jobs and strict08:00 cutoff.
4. After a matching real receipt exists, bind the planned multi-lane preparation
family: blocked intermediate lane versus clear final lane; safe two-hop exit;
second-hop fast rear/future-unsafe refusal; insufficient remaining road; no
request; matched feature-off and adjacent-hop controls. Preserve all twelve
existing coordination families and exact whole-drive criteria. Include current
forecast error/uncertainty/source checks with each new physical maneuver.
5. Complete the scoped broader release/default/rollback/publication/final-head
CI. Only physical source-bound results establish the capability. No curved-road,
new sensor, higher-speed or real-road support is added by these software checks.

The older zero-start capture worker is held under the explicit user request to
add behavior before testing. Retire it prospectively once the C32 queue is ready;
never mutate its frozen source or automatically run obsolete model qualification.
