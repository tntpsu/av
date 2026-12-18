# C26 — actual-command response characterization before robust exits

Status: all six actual-command signal-only design cases PASS awake/asleep on frozen a7c3b16/CI312 (44,400 correlated comparisons, zero violations). C27 all eight speed-preparation design cases also PASS on its separate frozen source. Controlled departure/return and independent whole-drive response qualification remain next; B05 remains active before B06.

## End goal and evidence boundary

The car signals lawful intent, observes actual traffic motion, adjusts speed to a named opening, and departs at the first fresh opportunity whose complete path and reachable fallback pass under every still-consistent response. A closing or uncertain gap must produce an appropriate hold or reachable return. Current measured-gap confirmation, sensor validity, body clearance, feedback deadlines, camera uncertainty, braking, comfort and scoring retain their original gates. All opening/holding/closing branches remain until a separately validated past-motion consistency rule can reject one.

C25 implemented the branch predictor, actual applied-signal history, source/first-command binding and gated planner adapter. Its six native-probe keep-lane captures establish targeted prediction design only. The three constant-base IDM actors and private bounded response law are declared simulator assumptions. Front/side/rear traffic still uses simulator assistance; this plan adds no sensors or real object perception.

## Ordered implementation slices

| Slice | Missing capability and owner | Completion evidence |
| --- | --- | --- |
| 1. Actual command signaling | A narrowly scoped experiment intention owner feeds the existing common command publisher. Native physics and rendering report actual application. | Fresh keep-lane start, continuous signal, explicit cancel and repeat indication; both relative roles; opening,holding,closing. No new departure permission. |
| 2. Speed preparation parity | Existing lowering-only speed owner, own-lane rear protection and actual controller arbitration; private forecast owners reproduce the production algorithm. | Exact first-command/longitudinal-owner parity, including stronger ACC and nonconstant speed. Verify actor physical conditional preference is separate from the ego gap-search prior. Qualify each actually used policy mode. |
| 3. Controlled departure and continuation | Independently admitted experiment contract plus existing production path/execution owner; response predictor remains an observer. | Complete real lane change and continuation with actual signal history, stable traffic identities, original full-path and independent-clearance gates. |
| 4. Controlled reachable return | Existing return owner within its reachable set and progress ceiling; actual cancellation at return source. | Actual return execution and full future-error coverage, with native delivery mismatch scored under the original error policy. No fabricated follower threat. |
| 5. Independent model qualification | Prospective whole-drive registry and qualification reader. | New development-disjoint raw drives, all required modes,roles,executed phases,display regimes and used controller/policy modes. Original source/error/physical gates pass. |
| 6. Response-aware traffic exits | Matching source-bound qualified native boundary and existing planner admission. | Opening,holding,closing,large unknown gap,worst-case refusal,post-commit recovery,no-request and off controls; named blocker continuity and first-qualified-opportunity evidence. |

Complete and inspect each design slice before expanding. A failure is retained and investigated; an unchanged retry earns no replacement credit. Use representative affected positives and hazard negatives during design. A full fresh matrix belongs to a frozen milestone candidate, separately scheduled under the existing testing policy.

## Experiment boundary required before departures

The current native departure prohibition remains outside an independently admitted characterization experiment. A frozen experiment manifest must bind the exact source/player, model/domain, track/overlay, case, initial conditions, intention program, trajectory/execution owner, physical bounds, complete maneuver/return horizon and original gates. Python and native owners must reject missing, malformed, changed, stale or mismatched permissions. Record the experiment owner distinctly; an accepted command receipt proves native application, not that the production planner selected the experimental maneuver.

The new model must not authorize its own validation. Derive a complete clearance budget before admitting a departure case from registered physical speed/acceleration bounds, source uncertainty, both body footprints and full maneuver/recovery duration. Require current measured clearance and lawful geometry as well as the existing path and confirmation checks. Derive any experiment bound from those contracts; do not add a tuning margin to make a case pass. The response activation range is not a departure clearance. An episode may start earlier and retain its actual indication history/latched role while the cars separate; never move,hide,recreate or substitute a blocking actor.

Slice1 can keep native road departures disabled: its experiment owner supplies only a prospectively bounded signal through the fresh common control path. Stale feedback cannot start,change or renew intention. Holding an already accepted intention preserves its original event/identity/deadline and records stale provenance; explicit cancellation/manual override still clears it. Steering and braking freshness are unchanged.

Before slice2 executes, audit the policy represented by each private prediction copy. A branch's physical actor preference must not leak its private response into the ego planner's gap-search assumptions. The production planner and its forecast copy must use the same allowed observations and prior policy. Yield-off data cannot qualify yield-on speed preparation.

## Prospective data and acceptance

Every case must be frozen before reading its future motion: truth branch for audit/scoring, initial relative role, signal origin/program, actual policy mode, geometry, model/domain identity, duration and expected executed phases. Retain all three forecasts and every eligible future error. Source eligibility may use only the current applied indication or an already evolving response episode. Never select a branch or a successful forecast after seeing the future. Never load archived controller snapshots.

The current reader's36-cell grid is a coverage floor:3response modes ×2relative roles ×3executed families ×2display regimes. It is not a ready campaign, and it does not yet encode additional intention schedules or distinct speed-policy coverage. Extend its prospective schema and negative tests where needed before such qualification; bind actual used policy modes rather than inferring coverage from a generic keep/departure label. Keep development hashes disjoint from new whole-drive holdouts and require actual keep,commit,continuation and recovery coverage.

The final enabled traffic-exit set must prove the slowdown creates the named opening, the same blocker passes continuously, and commitment occurs at the first complete fresh passing trajectory after unchanged current-gap confirmation. A favorable response alone cannot admit departure. Validate actual post-commit recovery separately from hypothetical fallback availability.

## Scope and next action

The actual-command and controlled speed-preparation design slices now pass their full registered awake/asleep grids. Next implementation task: independently bounded departure/continuation admission, using proven native physical bounds and existing control/path owners. Then execute reachable return and qualify independent whole drives before response-aware exit use. Native road departures remain disabled without that separately validated boundary.

No default promotion or merge. Protect existing01:30–05:30America/New_Yorkjobs. Full B05 still separately needs genuine own-lane follower hazard, multiple-lane preparation, curved preparation and the full highway qualification. B06 on-ramps follow B05; these prediction checks do not close it.


## Signal-only implementation checkpoint — December17

`behavior/signal_program.py` represents a finite start/cancel/resignal/cancel program using native physics time. The immutable program can select only an adjacent indication; it cannot carry steering,throttle,brake,speed or trajectory commands. `av_stack/signal_experiment.py` admits only a prospectively hashed development manifest bound to the current base model/configuration,domain,track,surface and keep-lane geometry. Response mode must be shadow,route unrequested,speed preparation off,road departures disabled and native probe absent. The experiment's hash is included in the final model/config identity; its base identity excludes that hash to avoid circular registration.

Requests use the existing common queue,actual command identity and original camera feedback deadline. Missing current history,camera support,accepted-command provenance,current lane ownership or a finite matching body epoch produces cancellation. Experimental attribution stays in the normal journal feedback context. Native accepted-application,manual-override and stale-intention behavior remain unchanged. Native road departures remain disabled without a new permission escape hatch.

Private read-only forecasts include the same known future own program and split response integration at its declared events. They continue to seed latent state only from actual past application history. This prevents a forecast from pretending an actual planned cancellation never happens. The signal-only policy rejects departure/return paths and native-probe sources. No branch is pruned and live controllers remain unmodified. The grader requires the same prospective program/hash in the case,runtime configuration and forecast packet and retains every eligible future error.

286focused checks pass,including the real route factory,current body history,common publication queue,complete three-branch background calculation,program expiry and inside-step cancellation,all existing causal-source/refinement controls and32native reference cases/3,232sampled states. An initial preparation run used the system Python without YAML and lacked its fixture/grader setup; that failed log is retained. The completed preparation and subsequent checks pass. Fresh captures will separately establish actual native start,cancel,resignal,render parity and future errors; these unit checks establish no native or exit qualification.


## First actual-command native attempt and own-source correction

The first120s awake opening-behind drive on e3c877f/CI311 passes all original physical/source/camera/scoring checks,but its model is NOT_MET:26,640correlated future points and17,434original-envelope violations. The car receives160signal transitions instead of4. The journal proves79fresh camera-supported cancellation requests during planned signal-on periods. The signal owner incorrectly coupled its own declared intention to current prediction-observation/route-row readiness. A benign publication-order lag could therefore issue an explicit fresh cancellation and restart the latent response. The native receipt/body clocks agree exactly; no clock tolerance is warranted. All raw,sidecars,errors,source bundles and original grader logs remain preserved. The other five cases remain unrun.

Four before-fix ordering controls fail against the unchanged owner using a retained native fresh command source. The isolated correction lets the current camera/control source own the signal-only program. A prediction observation may lag or be unavailable without changing this valid own intention. Fresh camera support,current finite body time,the original feedback deadline,physical/selected lane ownership,keep-lane execution and root chart remain required. Prediction history and qualification still independently gate forecasts and departures. No new native protocol,driving authority,numeric tolerance or safety/error threshold is introduced.296focused checks pass;required full/CI and corrected fresh native captures remain pending.

The first signal audit also crashes on six empty initial receipt rows before1.58s,while native rendering remains inactive and the program's first request is70s. The original grader stays frozen. A separately registered corrected audit may explicitly report unavailable startup receipt rows;it must reject any missing receipt after the first available one or any active indication during that prefix. This does not reclassify the first drive's real model failure or permit an unchanged native retry.


## Corrected awake signal outcome

All three120s awake cases PASS under registered evaluatorv3:opening behind,holding behind and closing ahead. Each has exactly4actual native start/cancel/resignal/cancel events,real response in both episodes,full required phase coverage and all original physical/source/camera/uncertainty/comfort/scoring/model gates.22,080correlated future comparisons,zero original-envelope violations. Current signal intention stays stable under valid camera/control source regardless of prediction-observation ordering. All three response hypotheses remain retained;no private native trait enters decisions.

The corrected opening recording originally passes physical/model checks but auditv2 rejects one Python/native deadline echo difference of1ULP. The separate v3 registration preserves that result and raw data,then re-evaluates the same capture without a new native run. It requires exact same-command native receive,input-copy,physics-input and signal deadline equality and matching physics epoch/frame;both native and published deadlines must cover actual application. Original command-clock validation is unchanged. No tolerance,value repair,error selection or enlarged envelope is introduced. All42v3 safeguards pass,including tiny contradictory native deadlines. Motion/phase code and original physical/model validators are unchanged. The e3c877f160-transition/17,434-violation attempt remains a real failed drive,unchanged.

Runtime checks:296affected,full8239PASS/16original skips/8expected failures,4isolated timing+1existingXPASS,66golden/comfort.143existing native tests are reused under complete221input/189player-file equality;no fresh native test claim. All raw/sidecar hashes and1,545independent source pins are preserved. Three screen-off cases remain unrun because Jump Desktop has an active remote connection;do not replace them with awake evidence. After those cases,continue speed-policy/actual-first-command parity and independently bounded departure/return characterization. A60case same-input audit finds no current schema0 policy difference from private preference variation,so it does not justify a speculative new driving rule;full trajectory and real yield-on validation remain pending.

[Checkpoint evidence](../../data/reports/o4_response_command_c26_2026_12_17/awake-checkpoint/summary.json). Signal-only development does not close B05 or enable the unqualified response model to authorize its own departures.


## Earlier speed-preparation checkpoint (historical)

C27 source `71c97b4`, frozen runtime `46d165f`/CI317, now passes opening and holding awake controlled-slowdown cases (12,000 correlated future comparisons, zero violations). Its signal-only comparison is acquisition-invalid after remote display interaction and a real native own-sensor gap; diagnostic physical/model/coverage failures are retained. Five C27 cells and three frozen C26 screen-off cells remain unrun. Complete the interruption review and remaining evidence before granting departure authority. The ordered departure/return/holdout/exit slices and independent clearance requirements above remain unchanged. [Current plan and remaining work](response-preparation-c27-2026-12-17.md#remaining-work).


## Completed actual-command design

All six original 120-second cases PASS awake/asleep under the separately registered evaluator v3, on the unchanged frozen runtime a7c3b16/CI312. Total 44,400 correlated future comparisons, zero original-envelope violations; exactly four actual indication transitions and all required response episodes/phases per drive. Minimum camera availability 99.762752%, all five empirical three-sigma coverages 100%, minimum original scored layer 99.777444. All 376 raw/sidecar hashes and 1,545 original/independent source copies are verified. The screen-off cases have no display wake or external interaction. Earlier actual signal-ownership failure and original v2 echo-audit mismatch remain preserved. No archived controller payload was loaded.

[Complete C26 design evidence](../../data/reports/o4_response_command_c26_2026_12_17/completed-design/summary.json). Signal-only success does not authorize a departure. C27 independently completes its eight speed-preparation cases; the ordered physical departure, reachable return, independent holdout and response-aware exit gates above remain.
