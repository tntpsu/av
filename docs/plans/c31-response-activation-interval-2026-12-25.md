# C31 response activation at the observed application epoch

**Scope update (2026-12-26):** All four awake designs subsequently passed on
`5bc697a890672eb2cbcfcabad72d1cea6be7107f`. The user then deferred screen-off
checks and authorized a display-on qualification plan. The idle asleep queue was
stopped/disabled with no asleep attempt. The
[new prospective plan](c31-display-on-qualification-2026-12-26.md) supersedes the
display dimension and pending campaign sequence below: explicit scoped runtime
admission, 24 independent awake cases, then current exit integration and the
scoped full release. This is not model qualification or B05 completion. The
original two-regime contracts, results and failures remain retained unchanged.

The end goal remains B05 coordinated traffic exits at current speeds. B12 higher
speeds is separate; B06 on-ramps follows B05. This correction must restore usable,
source-bound response forecasts before independent model qualification or driving
integration can advance. It does not establish any of those outcomes by itself.

## Original observation

Frozen source `0f43939bd559c4b7d4330b4707aea7ab203663ad` ran the first registered
350 s awake recovery case on December 24 at 05:30 New York time. Acquisition was
valid, with no external display interactions. Source application, physical
mainline behavior and the physical return passed. The original whole-case result
is **NOT_MET**: no forecasts completed, so the required producer-context check
has nothing to verify. The remaining seven cases were not attempted.

The response history latched `Activation role or range is unresolved by observed
history` at first signal application. Two original surrounding camera receipts
reproduce the rejection. The actor's metre-quantised station and the existing
1.1 m relative-position bound are retained. The original interval used the
minimum/maximum of both endpoint gaps plus a full receipt interval of motion on
either side, even at an exactly timed native application event.

Original recording SHA-256:
`f96098d3e331c8d93c0e4d7dc3ec349167d37eba86ba725891248b8a03304216`.
The raw, original reports, source, registered inputs and STOP remain unchanged.
[Published diagnostic evidence](../../data/reports/o4_response_activation_interval_2026_12_25/README.md).

## Calculation and invariants

Let the measured gaps at body receipts t0 and t1 be g0 and g1. The event t is
already in the received transition history, with t0 <= t <= t1. With the existing
relative-position error b and same-direction physical speed bounds Vo and Va,
the gap derivative lies between -Vo and Va. Every admissible event gap therefore
belongs to both intervals:

```
[g0 - b - Vo*(t-t0), g0 + b + Va*(t-t0)]
[g1 - b - Va*(t1-t), g1 + b + Vo*(t1-t)]
```

Intersect these necessary intervals with outward-rounded arithmetic. The later
receipt is already available to the current history update; no later drive
outcome or forecast truth enters this calculation. Reject an empty intersection.
Retain the original requirement that the complete interval proves one role and
lies within the original activation range, or proves the actor entirely outside
that range. Lane ambiguity, missing/late history and unsupported sources still
reject. A representative of the certified interval supplies only the discrete
role/range classification to `DriverResponse.observe`; it replaces no measured
station or driving input.

Keep all three open/hold/close hypotheses. Keep 1.1 m relative-position error,
0.2 s source-gap maximum, 75 m range, 13 m/s own and 15.1 m/s actor domain limits,
12 s future horizons and every existing numerical error/comfort/safety gate.
Native dynamics, perception, controller, posted limits and default modes are
unchanged. The model source identity does change; prior qualification cannot be
assigned to this candidate.

## Validation and sequence

1. Preserve and reproduce the original failure without executing archived
   controller/forecast pickles. Done: the original recorded pair fails under the
   original history source.
2. Exercise the corrected producer and existing negative cases. Done: 159 focused
   tests pass, including 16 new cases. Independent Decimal integration covers
   2,400 varying-speed paths, extreme endpoint errors and role/range boundaries.
   The first additional run had one incorrect enum assertion and 137 passes;
   that test error/output is retained, and the assertion now uses the actual
   enum identities. No production gate was weakened.
3. Complete the required full Mac suite, isolated timing and scoring/comfort
   checks. Verify unchanged native inputs against the original 284-test/build
   evidence. Publish the candidate and require its original exact-tree CI.
4. Prospectively register fresh source-bound awake/asleep design cases and keep
   previous failures excluded from independent data. Use the existing full case
   durations, 4 GiB/case reservation, 15 GiB floors and SSD identity. Do not retry
   the failed functional drive unchanged or credit an offline calculation as a
   new native result.
5. Run four awake and four asleep designs under the original contracts. Keep Jump
   connected for awake; require its disconnection for asleep. Preserve the
   20:00–08:00 capture window, 08:00 cutoff and 01:30–05:30 protected jobs. A new
   candidate failure stops the campaign for review.
6. Only after the targeted designs pass, separately freeze/register/schedule the
   48 independent drives. Preserve all coverage keys, source/producer bindings
   and original grading. Resolve actual SSD capacity if the complete reservation
   cannot fit; do not reduce storage safety budgets.
7. Bind a passing matching receipt to the supported exit runtime, demonstrate
   timely dense-traffic exits and refusal/recovery/follower-hazard/preparation
   families, then finish the applicable frozen release matrix, default/rollback,
   publication and final-head CI. B05 remains open until these requirements pass.

Simulator assistance remains explicit: complete GT traffic kinematics and mapped
own station, with camera-supported lane state. This adds no rear/side sensor or
real-road qualification.
