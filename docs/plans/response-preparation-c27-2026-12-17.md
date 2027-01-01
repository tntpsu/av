# C27: controlled slowdown and response-forecast parity

Purpose: selective development toward B05 traffic-exit coordination, before B06 on-ramps. C26 awake signal-only success (22,080 future comparisons) does not qualify speed preparation. Three C26 screen-off cases remain frozen separately; no C26 source or evaluator changes here.

## End goal for this slice

With actual evolving traffic, the car may use the existing lowering-only ExitYieldPlanner to prepare a gap behind the same named adjacent blocker. Its private three-branch response forecast must run the same speed policy, source-bound base preferences, changing road budget, stronger ACC limits and bounded request expiry as the live owner. No lane departure, exit release, default enablement or independent model qualification is granted by this experiment.

## Implementation

- An independently hash-bound development manifest explicitly grants signal and lowering-only speed preparation within a finite native-time interval. Shadow mode, navigation unrequested, ordinary yield disabled, coordination off, native road departures disabled, no native signal probe and no active lateral path remain mandatory. Signal-only experiments retain their existing scope. Conflicting owners and unsupported/mutated sources are rejected.
- Current camera/control owns the indication; prediction readiness cannot cancel it. Complete current observed kinematics and declared base preferences feed the speed planner. Private native response mode, phase and preference remain audit-only.
- Existing gap search, origin-lane follower protection, speed floor, comfort/jerk, remaining-road budget and normal min-only speed resolver are unchanged. The pure route budget calculation is shared with the private forecast and recomputed with predicted speed. Conditional actor motion retains its hypothesized preference; the copied ego policy receives source-declared base preferences with each branch's predicted positions and speeds.
- Every private step applies the same finite request window. Idle sources may have an idle past policy epoch only with no cap or pair and an exact current observation; active epochs stay strict. Forecasts retain open/hold/close, actual first-control inputs and no command/admission authority. Grading binds the window and policy prospectively, before future motion is read.

## Selective design validation

Required code checks: meaningful permission/source negatives; actual route-to-min-only-speed-resolver-to-forecast handoff; stronger ACC; fast close origin follower refusal with subsequent reactive recovery allowed; current and future activation/expiry; changing design-speed budget; immutable live owners; all three physical response branches and no hidden preference input. Then full Python, isolated timing and 66 scoring/comfort goldens. Reuse 143 native tests only after complete native input SHA equality and new private player/backup verification. Exact candidate-head CI must pass before native acquisition.

Prospectively register a three-actor laboratory scene, not a heavy-traffic claim: own-lane lead, adjacent named responder and own-lane rear. Root/selected lane stays 1, target 2, native lane changes false. Extend the exit decision far enough ahead to retain road budget. Use actual own indication start/cancel/resignal/cancel at 60/70/80/90 seconds, speed-preparation interval 60–100 seconds, 120-second cases. The expiry lies inside later 12-second forecast horizons. Responder start geometry must be registered before acquisition, not chosen by future error.

Run awake open/hold/close with a registered signal-only off comparison, sequentially; stop on first functional failure and preserve every raw/receipt/report/source bundle. Retain original physical, camera, uncertainty, source, command identity, comfort, scoring and response-error gates. Audit all actual speed ownership, named-actor continuity, relative crossing, active speed-policy coverage and post-window release. An actual pass must establish a nonconstant ego speed and same-blocker motion causally; scripted speed targets and actor removal earn no credit. Safety negatives may be covered by the closed-loop harness before selecting native representatives. Screen-off cases remain required for cadence-sensitive native evidence and pending if remote display activity prevents valid acquisition.

## Following this slice

After selective evidence passes, register separate bounded departure integration, preserve current reachable recovery/admission gates, then independent model holdouts and the complete frozen exit qualification matrix in an unattended window. Routine overnight jobs do not cover that matrix. B05 remains active until its complete contract passes; on-ramps follow it. No PR in this series is authorized for merge or default promotion.

## Initial implementation status (historical)

Implementation d049c57 passes389focused checks,8,290full Python checks,4isolated timing checks plus the existing timingXPASS,and66scoring/comfort goldens. The8prospective120-second native cells are prepared;221native inputs and189private-player files match the retained143native-test evidence. Exact-head CI and fresh captures remain pending. No C27 native capture or qualification credit yet. Full matrix and actual traffic exit remain pending.


## First native result and current-source correction

Original source322c070/CI314 is frozen unchanged with1,553independent source files. Awake open-on and matched open-off PASS(6,240future comparisons each);on slows9.5105to6.0454m/s and the named blocker passes67.499976s,while off retains it behind. Awake hold-on physically slows9.4277to6.0513m/s and the named blocker passes65.079977s,with all original driving gates PASS,but the model isNOT_MET402violations/6,199points. Stop applied;awake close and four screen-off cells remain unrun. All raw/sidecars/receipts and failed predictions are retained.

At96.079965958to96.319965873s the240ms gap exceeds the unchanged200ms history limit. Native logs also show208ms camera capture and112ms Update gaps. Forecast history correctly stays unavailable;the experimental speed owner was unintentionally coupled to it and permanently released its proposal on later fresh own-camera/current-traffic sources. Correction84dacbd separates those owners only for the explicit preparation experiment. The existing speed planner still rejects its own gap,and may recover only on fresh current data. Exact maximum own/actor speed limits and missing camera/actor refusals remain. Forecast history is not reset,guessed or granted admission;the native timing hiccup is not claimed fixed. Five meaningful guards and147affected checks pass;current full suite/CI/new native validation remain pending.

The original grader has a reporting-only initial-relative-role scalar naming the last episode role. Every per-episode role and gate is correct;the original report remains unchanged and the attempt summary explicitly annotates this. Correct future report metadata prospectively without changing any gate.


## Buffered-observation correction

Frozena910d8b/CI316 retains two new120s captures and1,559independent source files. Held-response passes6,240future comparisons/all original gates. Opening drives safely and passes2,121scoredpoints withzero violations,butrequiredsecond-episode/return/expirycoverage fails. At69.399975411to69.619975333s the controller gap exceeds200ms whilefive actual buffered native samples are admittedforthecamera. The response observer misses those real samples and correctlybecomes unavailable. Stop applied;sixothercellsremain unrun;allraw/receipts/originalassessmentsretained.

Source71c97b4 opts the existing bounded own-history API into only actor current station/speed/reaction and native applied-own-indication receipts. Pre-frame,post-inference and interframe ingestion feed those actual receipts into the passive response observer using each sample's already-initialized camera estimate before a newer image is fused. Capture cannot initialize/resetcamera state or stepcontrol/speed/lane owners. Original200ms gap/domain/uncertainty/actual-event/deadline/coverage/error gates remain unchanged. Future images or native frames,missing actors/real gaps,expired camera evidence andduplicate native contradictions still refuse. No private preferred speed/mode/phase/futureprofileis supplied.

Seventeen newchecks prove the same five-sample buffer fails witholdwiring and preserveshistorywhenconnected,plus missing/stale/future/conflicting-source negatives. Existing92camera/preparation/response controls pass. Full corrected-source checks,exactCI and freshnative remainpending. Repeat only on changed frozen source;failedopeningfamilyfirst. No gate relaxation,unchanged retry,defaultpromotion,B05completion or on-ramp work.

## Buffered-source fresh checkpoint

Frozen runtime `46d165f` (source `71c97b4`) has exact-head CI317 PASS, 8,312 full Python passes (16 skips, eight expected failures), 424 affected checks, four isolated timing passes plus the existing XPASS, 66 scoring/comfort goldens, 17 new buffered-source guards and 59 capture/grading guards. The 143 prior native tests are reused only under equality of all 221 native inputs and 189 player files; they are not fresh native tests. All 1,558 original and independent frozen source copies remain hash-equal.

Two fresh 120-second awake cases PASS every original physical/source/camera/uncertainty/comfort/scoring, signal, mechanism, speed-policy and future-error gate. Opening and holding each supply 6,000 correlated future comparisons with zero violations, including five forecast sources crossing the 100-second expiry. Opening slows 9.5286 to 6.0453 m/s; the same blocker passes at 67.079976 seconds. Holding slows 9.4706 to 6.0398 m/s; the same blocker passes at 65.159977 seconds. Both actual signal episodes and all required response phases are covered. The camera minimum is 99.7263%; all five empirical three-sigma metrics are 100%. These are three-actor laboratory keep-lane checks, not heavy traffic or physical departure/exit qualification.

The next signal-only comparison has invalid acquisition: new Jump Desktop remote-connection events occur during the capture. Its original receipt and raw recording remain unchanged. Separate offline diagnostics, always marked acquisition-invalid/no-credit, show a real own-sensor gap from 55.319980400 to 55.679980272 seconds. Native frame 3305 logs a 690 ms Update hitch and 709 ms camera gap. The original observer rejects moving reconstruction; the car stops before the 60-second signal program, with zero signal episodes/forecast comparisons and failed original physical, camera and coverage gates. This is not evidence that the comparison passed. The remote events and native hitch are observed; exclusive causation has not been established. No replacement or unchanged retry has run. The untouched awake closing case and all four C27 screen-off cells remain unrun.

All 103 new raw/sidecar files (1,070,802,659 bytes) have verified original hashes. Archived controller payloads were only hashed, never loaded. Full diagnostic assessments and failed earlier attempts remain pinned and retained. [Checkpoint evidence](../../data/reports/o4_response_preparation_c27_2026_12_17/buffered-checkpoint/summary.json).

## Completed selective design

All eight registered roles now have valid passing evidence on the original frozen runtime `46d165f`/CI317. The awake signal-only role is supplied by the separately registered disconnected acquisition; its original invalid attempt is retained without credit. No scene, policy, model, player, duration, physical/scoring/error bar or grader changed. Passing after disconnection does not prove that remote activity was the exclusive cause of the earlier native hitch.

| Registered role | Result | Correlated future comparisons | Native moving camera availability |
| --- | --- | --- | --- |
| awake_open_on_c27_buffered_history | PASS | 6,000 | 99.844961% |
| awake_hold_on_c27_buffered_history | PASS | 6,000 | 99.726349% |
| awake_open_off_c27_buffered_history | PASS | 6,240 | 99.848255% |
| awake_close_on_c27_buffered_history | PASS | 6,000 | 99.959742% |
| asleep_open_on_c27_buffered_history | PASS | 6,240 | 99.818116% |
| asleep_hold_on_c27_buffered_history | PASS | 6,000 | 99.891853% |
| asleep_open_off_c27_buffered_history | PASS | 6,240 | 99.634102% |
| asleep_close_on_c27_buffered_history | PASS | 6,240 | 99.121201% |

Total: 48,960 future comparisons, zero original-envelope violations. All actual indication, response-phase, named-actor continuity, lowering-only policy and request-expiry gates pass. Minimum original scored layer 99.767289; all five empirical three-sigma metrics 100%. Maximum first-command error 6.49501391559e-09. All 416 raw/sidecar hashes and 1,558 original/independent source hashes are verified; no archived controller payload was loaded. Screen-off receipts have no physical display wakes or external display interactions. C26 separately completes all six original actual-command cases on its own frozen source; no result is transferred between versions.

[Completed C27 evidence](../../data/reports/o4_response_preparation_c27_2026_12_17/completed-design/summary.json). This completes selective signal/speed preparation design, not a physical departure or independent response-model qualification.

## Remaining work

1. Independently derive and source-bind the physical clearance needed for controlled departure/continuation, then actual reachable return under the [C26 experiment contract](response-exit-characterization-c26-2026-12-16.md#experiment-boundary-required-before-departures). Prove actual native speed/integration/body bounds, current source/deadline identity, lawful geometry and the entire maneuver/recovery interval. A desired speed or the unqualified response model cannot authorize the experiment.
2. Bind those permissions independently in Python and native code. Reuse the existing path, measured-gap confirmation, final speed resolver, command publisher and reachable recovery owners. Reject missing, mutated, stale or unsupported permissions. Register the scene, intended own policy, phases and representative refusal/default controls before fresh driving; preserve all failures and original gates.
3. Carry the actual maneuver/intention and speed policy through every private branch, verify current-source/first-command parity and execute the controlled lane change and continuation. Then separately execute a reachable return. Use affected integration, required full Python/native/timing/golden/CI checks and selective fresh awake/asleep design cases before expanding.
4. Qualify new development-disjoint whole drives for every actually used response mode, role, maneuver phase and speed policy; the current 36-cell reader is a floor, not an automatic campaign. Only matching independent qualification/native admission may enable response-aware traffic exits. Prove first complete fresh passing opportunity, same blocker continuity and actual recovery.
5. Complete remaining B05 genuine follower-hazard, multi-lane/curved preparation, causal/control families and the separately scheduled frozen highway qualification before B06 on-ramps. Existing 01:30–05:30 jobs remain protected. No merge or default promotion is authorized.
