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

## Status

Implementation d049c57 passes389focused checks,8,290full Python checks,4isolated timing checks plus the existing timingXPASS,and66scoring/comfort goldens. The8prospective120-second native cells are prepared;221native inputs and189private-player files match the retained143native-test evidence. Exact-head CI and fresh captures remain pending. No C27 native capture or qualification credit yet. Full matrix and actual traffic exit remain pending.


## First native result and current-source correction

Original source322c070/CI314 is frozen unchanged with1,553independent source files. Awake open-on and matched open-off PASS(6,240future comparisons each);on slows9.5105to6.0454m/s and the named blocker passes67.499976s,while off retains it behind. Awake hold-on physically slows9.4277to6.0513m/s and the named blocker passes65.079977s,with all original driving gates PASS,but the model isNOT_MET402violations/6,199points. Stop applied;awake close and four screen-off cells remain unrun. All raw/sidecars/receipts and failed predictions are retained.

At96.079965958to96.319965873s the240ms gap exceeds the unchanged200ms history limit. Native logs also show208ms camera capture and112ms Update gaps. Forecast history correctly stays unavailable;the experimental speed owner was unintentionally coupled to it and permanently released its proposal on later fresh own-camera/current-traffic sources. Correction84dacbd separates those owners only for the explicit preparation experiment. The existing speed planner still rejects its own gap,and may recover only on fresh current data. Exact maximum own/actor speed limits and missing camera/actor refusals remain. Forecast history is not reset,guessed or granted admission;the native timing hiccup is not claimed fixed. Five meaningful guards and147affected checks pass;current full suite/CI/new native validation remain pending.

The original grader has a reporting-only initial-relative-role scalar naming the last episode role. Every per-episode role and gate is correct;the original report remains unchanged and the attempt summary explicitly annotates this. Correct future report metadata prospectively without changing any gate.


## Buffered-observation correction

Frozena910d8b/CI316 retains two new120s captures and1,559independent source files. Held-response passes6,240future comparisons/all original gates. Opening drives safely and passes2,121scoredpoints withzero violations,butrequiredsecond-episode/return/expirycoverage fails. At69.399975411to69.619975333s the controller gap exceeds200ms whilefive actual buffered native samples are admittedforthecamera. The response observer misses those real samples and correctlybecomes unavailable. Stop applied;sixothercellsremain unrun;allraw/receipts/originalassessmentsretained.

Source71c97b4 opts the existing bounded own-history API into only actor current station/speed/reaction and native applied-own-indication receipts. Pre-frame,post-inference and interframe ingestion feed those actual receipts into the passive response observer using each sample's already-initialized camera estimate before a newer image is fused. Capture cannot initialize/resetcamera state or stepcontrol/speed/lane owners. Original200ms gap/domain/uncertainty/actual-event/deadline/coverage/error gates remain unchanged. Future images or native frames,missing actors/real gaps,expired camera evidence andduplicate native contradictions still refuse. No private preferred speed/mode/phase/futureprofileis supplied.

Seventeen newchecks prove the same five-sample buffer fails witholdwiring and preserveshistorywhenconnected,plus missing/stale/future/conflicting-source negatives. Existing92camera/preparation/response controls pass. Full corrected-source checks,exactCI and freshnative remainpending. Repeat only on changed frozen source;failedopeningfamilyfirst. No gate relaxation,unchanged retry,defaultpromotion,B05completion or on-ramp work.
