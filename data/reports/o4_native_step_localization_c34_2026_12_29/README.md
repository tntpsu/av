# C34 native-step localization and posted-limit braking

B05 current-speed coordinated traffic exits remains open. B06 on-ramps and B12
higher speeds remain later, separate milestones. No default promotion or fresh
qualification credit is claimed here.

C33 passed all four complete awake design drives, then two independent cases.
The third independent case, close/ahead/keep/coupled, failed the native own-motion
monitor. Acquisition/source/operating support passed; the original drive and STOP
are retained. Twenty-one independent cells were untouched. Do not reclassify or
retry that functional failure on unchanged source.

The lower posted limit clipped velocity at 96.659965753s. Localization used the
previous speed for that completed native physics step, introducing an 18.6mm
station residual against a 1mm source sigma. Innovation 89.4087 exceeded 25;
continued rejection expired the unchanged 0.2s localization limit and requested
a stop. Small actual negative road-forward suspension recoil after that stop
correctly failed the physical monitor. The monitor must remain strict.

The observer now uses measured endpoint speed only for a witnessed single
completed native physics step. Other prediction/gap propagation retains its
original causal hold. It keeps the original gyro/wheel inputs, uncertainty,
innovation, source, age, initialization and physical-motion checks. The exact
recorded step now has innovation 0.07860 and residual 0.142mm with PSD covariance;
this is diagnostic replay, not replacement capture/qualification.

The spatial speed owner also accounts for the existing planner jerk allowance
on approaches to posted-limit reductions. Its analytic three-phase braking path
starts and ends at zero acceleration and stays within the existing deceleration
and minimum adaptive jerk allowance. It only lowers the old speed ceiling;
curvature, acceleration, posted limits and the downstream planner/controller
remain in the same owner chain. There is no new tuning knob or speed increase.
Overlapping constraints still take the conservative minimum; this does not claim
global third-order feasibility across arbitrary intersecting constraints.

Both changed observer sources now join the model identity so an older receipt
cannot authorize their replacement, alongside the existing complete producer
source closure. Fresh source-bound design and independent drives are required.

Validation: 328 affected checks pass, including causal future/gap/source
negatives, exact boundary/loop/reacceleration tests, independent time-domain
integration of triangular/trapezoidal braking, and full production longitudinal
chain at 20/50/100ms cadence without native velocity clipping. Arrival tolerance
and comfort/error bars are unchanged. A fault injection removing the approach
correction makes the new closed-loop regression fail. Required complete Mac,
isolated timing, scoring/comfort, original exact-tree CI and fresh native driving
remain separate gates; native/player reuse requires complete input equality.

See [the C34 plan](../../../docs/plans/c34-native-step-localization-2026-12-29.md).

The first complete-code attempt was retained without credit: this new checkout
lacked the explicit actor-kernel build and existing recording links, and two
fixtures assumed the previous timing/setup. The actor kernel is now explicitly
built with the original flags and byte-identical binary identity; 324 links
restore the prior local recording coverage without copying or changing raw data.
The expiry fixture now places the first speed-9 endpoint at 10.02s, matching its
first moving position interval; its expiry/rejoin assertions remain unchanged.
The straight-profile fixture constructs the actual production governor used to
derive the jerk allowance. All 49 corresponding checks pass. A new frozen
complete Mac/CI attempt is required; the earlier coordinator stopped before any
stationary proof or capture and remains retained.
