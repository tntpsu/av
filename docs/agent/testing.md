# AV validation workflow

**Last updated:** 2026-12-13 — C6 model/physical exit/replayPASS; camera delivery remains NOT_MET. Previous: 2026-12-13 — C6 same-source worker departure/hold and exact native width replay; native qualification pending.

**C6 fresh outcome:** All6model checks PASS(33,519correlated future observations,zero envelope violations). Enabled awake physically exits with one pre-window commit,1.08s confirmation and original-source replay5.45s; same blocker20 passesahead, no collision/boundary violation,all5sigma100%. StillNOT_MET98.0143%camera availability/57expirations; median passing calculation50.72ms. Exact runtimeCI279attempt2/full7619/timing/scoringPASS; cancelledattempt1basedonstale logsretained/corrected. Thread separation preserves results but does not solve delivery. Next isolated source reduces actual exact calculation overhead; all7raw drives/3unruncomparisons/fullrelease retained. B05active beforeB06. [Evidence](../../data/reports/o4_exit_traffic_c6_2026_12_13/summary.json).

**C6 implementation checkpoint:** Same-current-input primary and independent hold can run in the existing bounded workers, with strict epoch/hash/deadline/full-passing-horizon/check-set validation;165affected checks and22original-source replays pass(all3saved passing candidates exact). Native width replay uses exact float road-width/division arithmetic with one-ULP negatives. Offline wall time remains about49ms; actual delivery improvement is unproven. Fresh6model checks then enabled driving/full release remain pending. Preserve allC5failures and raw sources; no gate/default/controller/CNN/traffic changes. [Plan](../plans/traffic-exit-c6-2026-12-13.md).

**C5 fresh outcome:** All6model checks PASS (33,518correlated future observations,zero envelope violations); runtime716cd1b CI277/full7,595/timing/scoring PASS. Enabled awake physically exits with one pre-window commit after1.02s confirmation, no collision/boundary violation, all5empirical3sigma100%. Qualification NOT_MET:97.7261%camera availability/65expirations and replay lane-width representation mismatch. Exact native float road-width/division arithmetic explains the reader failure offline without tolerance; remaining computation latency needs correction. All7raw drives retained;3comparisons/full release pending. No unchanged retry/promotion; B05active before B06. [Evidence](../../data/reports/o4_exit_traffic_c5_2026_12_13/summary.json).

**Active traffic-exit C5:** Producer now rejects remaining-path observations before path.u0using the consumer's already-existing domain. Exact failed C4input remains unchanged/rejected; no tolerance/value correction/driving restriction. Idle recovery workers use public shutdown/join after work completes; outstanding work retains bounded owned-worker kill. All150affected checks PASS. C4three raw captures/failure remain preserved and excluded; new6model/native and enabled driving/full release remain pending. Parallel same-current-source assessment, CNN/controllers/traffic/confirmation and all thresholds unchanged. [Current plan](../plans/traffic-exit-c5-2026-12-13.md).

**C4fresh checkpoint:** First2awake model checks PASS; braking physically PASS but model NOT_MET on one continuation source6.73026e-11m before path start at the same epoch. Consumer interval validation correctly rejects it; producer omits the matching lower bound. All3attempts/raw/frozen sources retained; asleep3and enabled0unrun. Runtime cf8128d CI275/full7,590/timing/scoring checks pass separately. Next isolated fix aligns producer with its existing domain, without correcting source values, tolerance, gate relaxation or driving restriction. B05 remains active before B06. [Evidence](../../data/reports/o4_exit_traffic_c4_2026_12_13/summary.json).

**Active traffic-exit C4:** Bounded prewarmed independent-recovery process pool; exact input/token/native-frame/epoch/horizon binding, current feedback deadline, failure/stale/malformed/closure checks and same-source serial fallback. Original full diagnostic and passing prediction/recovery math remains. All145affected checks and30saved native-source replays pass; measured offline passing median46.86ms versus88.13ms serial. Fresh source model/driving/full release remain pending. Preserve C3's NOT_MET enabled drive and all earlier evidence. No model policy, scene, controllers, confirmation, thresholds or default change. [Current plan](../plans/traffic-exit-c4-2026-12-13.md).

**C3 fresh outcome:** All6model trajectories PASS (33,705correlated future observations,zero envelope violations); runtime db7d053 has green CI273 and full7,560local passes. Enabled awake120s remains NOT_MET:0commits/noexit,98.1191%camera availability,72expirations,100%all-five empirical3sigma.11complete candidates pass transiently. Same-input parallel recovery preserves all4saved passing snapshots while reducing median assessment88.96ms to47.05ms offline. Next isolated source: bounded current-job worker, exact epoch/input binding, fault/stale/deadline/shutdown checks, then fresh relevant qualification. Preserve all failures; B05 and full release remain active before B06. [Evidence](../../data/reports/o4_exit_traffic_c3_2026_12_13/summary.json).

**Active traffic-exit candidate3:** Stop live new-departure evaluation after an unchanged interval check has already failed; passing candidates retain complete predictions and independent recovery. Original-source replay27snapshots matches full diagnostic results, decisions and exact motion prefixes. Fresh model/native driving remains pending for this changed source. Preserve candidate2's six model passes and failed enabled drive separately. B05 stays active before B06; no gates, controllers, traffic fixture or defaults change. [Current plan](../plans/traffic-exit-c3-2026-12-13.md).

**Traffic-exit C2 checkpoint:** All six fresh model checks pass;34,107correlated future observations,zero envelope violations. Executable f7476a5 has green exact-head CI. Enabled awake traffic exit remains NOT_MET:0commits/noexit,96.6108% camera-command availability,110expirations; eight complete candidates pass transiently. Comparisons/threats/full release remain pending. Preserve all failed sources and raw SSD captures; no unchanged retry or promotion. Next isolated candidate investigates exact early rejection after an existing safety failure, with full passing-candidate/recovery assessment and unchanged gates. See the [C2 result](../plans/traffic-exit-c2-2026-12-13.md).

Choose the validation scope before launching Unity. The user's default is focused checks during design and a separate unattended overnight run for the full milestone qualification. Honor an explicit request for a different scope or time. This policy organizes when tests run; the acceptance criteria remain in CLAUDE.md, the scoring registry and the active feature's registered contract.

## During design

Start with the affected unit, integration or existing closed-loop harness checks. Select live cases from the change's causal impact: the changed maneuver, its relevant safety-negative or failure case, and representative unaffected controls. For an exit-preparation change, that can mean an intended/traffic exit, blocked or accelerating-follower refusal/abort, and mainline continuation. Select the actual cases from the current feature contract rather than treating that example as a permanent list.

Expand the focused set when evidence or dependencies warrant it. A shared estimator, steering writer, bridge clock or speed-owner change needs controls from the affected operating conditions. Keep the relevant awake/asleep arms for cadence-sensitive or lateral changes. If one display regime is unavailable, record it as pending and continue useful independent design work. Do not convert every iteration into a complete fresh driving matrix.

Explain the difference between the safety of the observed behavior and whether a named negative hazard was exercised. Safe preemptive avoidance can be a useful driving result while a registered post-commit-abort control remains NOT_MET for coverage. Preserve its original outcome and source; prospectively construct a separate threat that actually occurs. Do not add a driving restriction only to force a test's sequence. Model-domain limits need their own assumptions/evidence; changing those limits requires appropriate validation.

Use the registered scenario duration and enough road to include the trigger, maneuver, completion or safe refusal, and settling behavior. An explicitly bounded development clip can answer a narrow mechanism question, but it earns no full-road qualification credit. Never shorten a registered qualification or lengthen it to dilute failures.

Required code checks still follow CLAUDE.md. Targeted live driving does not waive scoring regression, affected controller/harness suites, native tests or full Python/isolated timing checks when the repository requires them. Do not add broad native runs for prose-only changes.

Read existing cross-track results for context, matching the recording's scenario, configuration, producer and source history. Historical data cannot demonstrate a new controller's behavior. It can still support diagnosis; fresh live design checks are needed on the selected changed-code cases. A scorer-only change is first evaluated by offline revalidation, with scoring drift distinguished from behavior change.

## Frozen milestone qualification

After the focused checks pass and the implementation is stable, freeze the executable/model/configuration, native player, maps/assets, acquisition/grading helpers, case IDs and durations required by the milestone contract. Run that complete registered matrix, including both display regimes, comparisons and default/rollback probes when specified. The active contract defines the matrix; a new feature does not silently inherit a different feature's count.

While that run waits for its overnight window, preserve the frozen checkout and artifacts. Continue further design in an isolated checkout or candidate so the queued qualification remains reproducible. Its eventual verdict applies to the tested version; later executable changes need their own appropriate validation.

Schedule the broad run separately for an unattended overnight window using the user's existing authorization and preferences. Verify the saved job, local time and execution environment; account for the existing nightly jobs and repository operating window. Do not change other schedules or assume a reminder runs a local simulator. Keep the selected host available and avoid other computer-use activity during captures. Run captures sequentially, with heavy analysis, builds, tests and video encoding outside the acquisition interval.

Retain valid frozen captures across documentation-only commits and an audited environment interruption. Verify the relevant pins and complete unique case coverage. Keep interrupted recordings without credit, and register any environment-only replacement prospectively with the original inputs. Do not retry a functional failure on unchanged code hoping it passes. Relevant executable drift invalidates the affected evidence and requires an appropriate new qualification; do not silently rebaseline pins.

Development/training data and final qualifying whole drives stay separate. Keep all failures, raw receipts and explicit simulated/ground-truth assistance. A chart label, observer flag or partial pass cannot establish physical maneuver completion.

## Routine nightly maintenance

The normal code-test job and road/traffic sweeps have different coverage. The sweeps primarily recheck saved recordings and have bounded fresh-run budgets, documented in [SCRIPT_RUNBOOK](../SCRIPT_RUNBOOK.md). They do not automatically capture the complete fresh matrix in both display regimes. Report actual new captures and actual source freshness. Do not call saved-recording rescoring a fresh end-to-end run, or turn every maintenance night into a full milestone campaign.

## Reporting and release

State the purpose, cases/display regimes exercised, source/configuration and verdict. Distinguish targeted design checks passed, full qualification pending, and full qualification passed. Include deferred cases and retained failures. Keep the existing safety, uncertainty, freshness, comfort and score gates unchanged.

Do not declare the milestone released or complete until all of its required qualification, evidence publication, default/rollback checks and exact-final-head CI requirements actually pass. A documentation/skill update needs documentation and skill validation, not a repeat of previously qualified native driving.

## Entry points

- Codex: the local `av-validation-workflow` skill routes here.
- Claude: `/iterate`, `/plan-feature`, `/run`, `/e2e` and `/validate` route here; `/revalidate` remains the offline scorer check.
- Current case lists, source flags, model identity and display requirements: [current state](current_state.md), [architecture](architecture.md), [roadmap](roadmap.md), and the active plan they reference.
- Script behavior and routine nightly coverage: [SCRIPT_RUNBOOK](../SCRIPT_RUNBOOK.md).
