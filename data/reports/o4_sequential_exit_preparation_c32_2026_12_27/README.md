# C32 coordinated lane-by-lane exit preparation

Current implementation adds one adjacent preparation target shared by the
response yield policy, signal request, staged admission and the exact candidate
path/timing. The route goal remains the final exit lane. An active path retains
its target even after the body crosses its divider. Once a hop completes, the
next lane gets a new gap search, rather than inheriting the old lane's pair/cap.
The existing complete lane-sequence budget is required for a multi-hop start.

Staging also accepts the navigation-derived preparation window, so the next
hop can be reconsidered after the first. Forbidden boundary/budget waits remain
unsupported. Legacy producer/default-off staging retains its previous boundary.
All existing qualification, current command/source, three-mode full horizon,
body/braking/comfort/deadline/confirmation/dwell/active-recovery rules remain.
No controller gain, perception weight, speed limit or sensor default changed.

Actual software evidence: 146 affected checks pass, then 87 staging/admission
checks pass after adding the navigation-window/early-return rules. The final
62-check focused run passes on the final source, including 35 new tests.
Tests use the production response adapter/three-hypothesis evaluator, actual
yield policy and lane-change planner. Synthetic unit qualification is explicitly
unit-only; no driving receipt is issued. The planner completes separate0->1
and1->2 paths and rejects stale/missing second-hop timing. The real yield policy
selects the blocker in lane1 even when the final exit is lane2.

Original failures are retained: two first-hop checks exposed a stale cached
route-budget row in the reused test fixture; clearing the fixture's epoch cache
restored the real two-hop budget. One expanded test used the wrong existing
reason string; the assertion now checks awaiting_coordinated_candidate. An
affected command referenced a nonexistent test filename and collected zero.
No functional native drive was retried.

All211native inputs match the existing315-pass source manifest. Native/player
evidence can be reused under exact native-source identity. Required full Mac/CI
and fresh source-bound native designs remain pending.

The user's explicit development-before-testing instruction held the prior
zero-start worker PID38393 without restarting it or changing any other schedule.
The previous584candidate/qualification cannot establish C32's new model identity:
these consumer files are part of MODEL_SOURCES. Preserve the prior queue and
register fresh C32 sources/IDs before driving; do not silently transfer credit.

This is implemented software behavior, not physical multi-lane exit qualification.

A further continuous122-observation causal-history check passes: the first
applied signal targets lane1, the body reaches lane1, and the next accepted
signal targets lane2. The same response history retains open/hold/close seeds
and all24actors without a reset. Its first run passed all62other cases but
used string labels against the actual ResponseMode enum; only that assertion
was corrected, then the new test passed separately. Final unique focused
coverage is63 (the62-pass run plus this1), including36new tests.
