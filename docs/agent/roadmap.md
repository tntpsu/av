# AV Stack — Outcome Roadmap

**Last updated:** 2026-12-08 11:59 EST — focused exit qualification passes; full sweep scheduled tonight. Previous: 2026-12-08 10:24 EST — exit timing repair verified in development; fresh qualification pending.

**O4 physical exits — focused qualification passes; full sweep tonight:** All16physical exit cases pass in both displays, as do all10feature-on matched comparisons. All10feature-off fork comparators fail and remain reported. The18valid original highway recordings pass partial analysis;60original cells and4default/rollback probes remain. Two display-interrupted recordings are retained without credit. The user requested selective daytime checks and a separate full qualification tonight; the one-time21:00EST task resumes the prepared frozen continuation. Tested executable head9fa283c has exact-head CI success; full7,273Python/four isolated timing/44native checks pass. No CNN/gain/speed/gate/default change. Root rear/side traffic is declared simulator assistance; branch rear/side remains unknown. Full milestone completion, publication and exact-final-head CI remain pending. Report: `data/reports/o4_exit_execution_focused_2026_12_08.json`.

**O4 moving-junction perception — 2026-12-08 00:35 EST:** Continuous joint station/lateral/body-heading estimation and full covariance are validated in shadow on two fresh native drives (awake/asleep), with four causal main/alternate-chart replays. Minimum moving availability and uncertainty eligibility 99.5106%; all station/lateral/body/course empirical three-sigma coverage 100%; maximum lateral error 0.02126 m. Four coordinate changes preserve world pose, covariance and original image identity; overlapping paint IDs remain unresolved where appropriate. Localization is explicitly ideal simulator GNSS/map assistance, exposing scalar analytic station only. Frozen CNN, normal mainline camera-feedback default, controllers, speeds and gates are unchanged. Conservative matching acceleration preserves exact hypotheses and full estimator sequences. This is offline moving-shadow evidence, without live command-delivery or physical exit completion credit. Next: shared physical branch path/collider and all-writer integration, then the seven registered exits plus original 39×2 matrix before promotion; merges follow exits. Contract: `docs/plans/o4-moving-junction-perception-2026-12-07.md`; report: `data/reports/o4_moving_junction_perception_2026-12-07.json`.

**Historical O4 actual-camera and visible-paint study — 2026-12-07 19:15 EST:** The real car camera/hood now captures source-bound junction paint. Native projection and root-render controls pass; the unchanged runtime decoder has 1.08–2.05 px nearest-paint p95 error across 22 observed side sets. The quarantined matcher finds unique boundary hypotheses in 10/11 static images (maximum lateral error 0.02352 m). The remaining fork image retains a pose candidate while boundary identity stays unresolved and unavailable. The original 80% native-pixel screen remains FAIL, but its exact output-grid/hood ceiling is only 60.4–71.1%; that diagnostic cannot determine retraining or release. No training, new drive, default change or exit steering occurred. Next: causal hypothesis fusion, joint station covariance, then common-path/all-writer integration and registered physical exits in both display states. Contract: `docs/plans/o4-mounted-camera-visible-paint-2026-12-07.md`; evidence: `data/reports/o4_mounted_camera_visible_paint_2026-12-07.json`. Mainline camera-led qualification remains unchanged.

**Camera-led lane feedback released — 2026-12-07 08:04 EST:** `camera_lane_map_context` is the normal lateral-feedback default. All 39 registered cases in each display regime pass (78 unique cells), five matched baseline/camera pairs per regime pass, and both normal-default loading probes pass. Minimum actual moving camera-command availability 99.1786%; minimum layer 96.0037; minimum empirical position/body/course three-sigma coverage 100.0000%; maximum lane-position estimation error 0.05526 m. Measured maneuver tracking overhead is at most 0.1950, within the unchanged 0.50 reserve. The frozen refined CNN, speeds, controller laws/gains, scoring bars and 200 ms native freshness deadline are unchanged. Maps still provide route geometry and assisted GNSS/map-station localization; own sensors are simulated, and rear traffic remains `gt_lane_table`. Raw truth stays separate for grading/protection; unavailable camera state requests a stop and never a truth-steering fallback. Eighty byte-identical qualified recordings are published; failed and interrupted attempts remain uncredited. Rollback: `config/exp_ab_lane_reference_lane_model.yaml`. See `docs/plans/perception-lane-feedback-integration-report-2026-12-06.md` and `data/reports/perception_lane_feedback_release_2026-12-06.json`. O4 physical exits, then merges, follow the opt-in topology/intent slice; implementation plan: `docs/plans/o4-exits-onramps-master-plan-2026-12-06.md`.



## Historical checkpoints (retained)

Dated acquisition notes below describe earlier runtime states. The release summary above defines the current source and qualification; current O4 work follows the linked implementation plan.

**Historical command-timing checkpoint — 2026-12-06:** Six fresh highway/hairpin/hill ×awake/asleep cells PASS with7,722images and7,723verified first physics-input commands; camera+interframe writers exercised in every cell, zero event gaps/conflicting IDs/collision/e-stop/lintFAIL or physical asleep wakes. Python queue/send events and Unity receive/input-copy/physics use are distinct; held commands retain first application time and growing sampled image age. Both initial launch and mixed-callback clock-check misses remain preserved. Full6,714pass/16skip/8xfail; isolated4pass+existingXPASS; Unity6EditModepasses. Neural weights/config/control laws/scoring unchanged; runtime steering remainslane_model. Uncertainty calibration, boundary association, all-writer camera integration and paired/39x2closed-loop qualification remain before O4. `docs/plans/perception-command-clock-report-2026-12-06.md`, `data/reports/perception_command_clock_validation_2026-12-06.json`.


**Historical direct-physics/motion-shadow checkpoint — 2026-12-06:** Exact image/vehicle physics metadata now survives every transport/recording path. Original first attempt failed (camera metadata omitted at the Form→decoder handoff) and is preserved. Corrected frozen 6/6 highway/hairpin/hill × awake/asleep cells PASS: 7728 images with 100% matching supported physics clocks; all scored layers >= 96.9337; no collision/e-stop/lint FAIL/physical asleep wake. Full 6,684 pass / 16 skip / 8 xfail; isolated 4 pass + 1 XPASS. Only 611 of 7,561 states meet the unchanged provisional 0.30 m clearance-uncertainty budget; that gate remains open. Offline native-clock observer replay is development evidence with unchanged provisional priors, causal held own sensors and assisted map context, not a shared steering-source promotion. Neural weights/configuration/control laws/scoring thresholds unchanged. Generic command-apply epochs, bounded/calibrated uncertainty, maneuver association and all-writer closed-loop qualification remain before O4 exits/merges. Report: `docs/plans/perception-physics-clock-report-2026-12-06.md`; canonical JSONs `perception_physics_clock_validation_2026-12-06.json`, `perception_physics_motion_shadow_2026-12-06.json`.


**CI Linux portability and runtime — 2026-12-06:** Hosted run240 on `3750e11` executed the full suite:6307 passed/296 skipped/8 xfailed, with16 nightly-guard failures (BSD date/stat on Linux and absent zsh). Fixed explicit BSD/GNU date/stat dispatch, kept retry deadlines/lock/classification behavior, installed zsh in CI and added a focused platform guard gate before the full run. The log also measured793.295s in one oval test; batching its exact1000-point numerical integration keeps every traversal assertion and now matches the retained scalar reference. Verification:94 focused Mac checks pass; full6624 pass/17 skip/8 xfail (101.47s); isolated timing4 pass+1XPASS (4.60s). Failed runs and unstarted Docker preflight remain preserved, with no Linux pass inferred from Mac results. The next hosted current-head run remains the remote acceptance gate. Controller, model, scorer, map and Unity sources are unchanged.

**CI runner correction:** Run239 on `b5370dc` failed at interpreter setup: Ubuntu26.04 (`ubuntu-latest`) has no Python3.14.3 x64 build. Published manifest blob `8468b3406cb309a299b2ead4109d0a2b2467153b` confirms24.04 support, so CI now pins `ubuntu-24.04`. This first repair miss is preserved; GitHub must verify the resulting current head.

**GitHub CI repair — 2026-12-06:** User prioritized repository CI before further perception integration. Run 238 on `90eec9e` failed with 12 collection errors because the workflow used Python 3.10 while the validated local interpreter is 3.14.3. The workflow now pins 3.14.3, splits non-timing/serial solve-timing like the nightly policy, and collects coverage in the first pass rather than executing the whole suite a second time. The runbook gate now checks the entire push/event-base range, with history and quoted path arguments; four isolated Git-history controls pass. A tracked-files clean checkout reproduced one additional golden-only parity assumption (6,334 passed, 278 skipped, 8 xfailed plus that failure); its correction keeps per-golden checks and always executes an independent synthetic PP/LMPC/Stanley case. Corrected parity: 7 passed on the Mac; 1 passed / 6 explicitly missing-recording skips in the clean checkout. Initial failures are preserved under the CI repair workspace. Production controller, model, config, scoring and Unity sources are unchanged. Current-head GitHub Actions is the authoritative remote gate; verify it before declaring CI healthy or resuming perception work. [Original failed run](https://github.com/tntpsu/av/actions/runs/47653971071).

**Checkpoint:** `318e567` contains the tested causal geometry adapter, clock diagnostics and first-attempt evidence. Required improvement-log entry 163 records the time/distance-domain fix. The checkpoint and this log are included in the authorized push; runtime steering remains unchanged.

**Historical capture-aligned geometry — 2026-12-06:** Four first-attempt 60 s capture-clock cells (highway/hairpin × awake/asleep) PASS: all 5,163 images have matching, monotonic direct capture metadata; both asleep cells have no physical display wake; all layers>=95, zero collision/e-stop/lint FAIL. Hairpin WARNs retained. Median image-minus-vehicle time is about -33 ms awake/-50 ms asleep; these are not command ages. The new offline `perception/capture_context.py` and `tools/analyze/analyze_capture_lane_geometry.py` use a causal prior sensor anchor and explicit plan-view→3D surface-station conversion. All 5,049 moving/keep frames have geometry estimates; 4,415 have interpolated physics-clock development grades and 634 edge-ambiguous epochs remain censored. Per-drive position abs p95 1.83–3.31 cm, world body-heading 0.207–0.409°. No control qualification follows. PhilViz now checks direct capture identity/progression; historical missing fields SKIP, explicit unknowns WARN, contradictions FAIL. Full regression 6601 passed / 17 skipped / 8 xfailed; isolated timing 4 passed + 1 XPASS; 21 new mechanism checks pass. Report: `docs/plans/perception-capture-alignment-report-2026-12-06.md`; canonical JSONs: `data/reports/perception_capture_clock_validation_2026-12-06.json`, `perception_capture_geometry_development_2026-12-06.json`. NN/config/controller/scorer unchanged. Next: native-clock motion replay, exact capture-pose/command epochs, uncertainty calibration and maneuver association before a shared reference switch. Scratch captures remain outside production score/history; generated overnight reports excluded.

**Historical perception-feedback integration — 2026-12-06 07:25:** Phase0 checkpoint `e5a83b5` and required fix log `4ac9423` were pushed and verified on GitHub. Motion checkpoints `f234ea3` / `eb0fc42` and capture-clock checkpoints `acdc21e` / `6416e15` are pushed. Implemented the unconnected `perception/lane_state.py` research observer and `tools/analyze/analyze_lane_state.py` replay. Camera lane pose + simulated scalar speed, gyro and own-wheel encoder estimate position, body heading and course separately, with nonmutating 20/50/100 ms prediction and explicit uncertainty/age/source flags. All 14,124 moving/keep attempts produced shadow states (14,123 observations + 1 propagated interval); per-drive position abs p95 is 1.29–2.29 cm, course 0.216–0.642 deg; 100 ms position abs p95 is 1.47–2.64 cm. These are DEVELOPMENT metrics on an unverified observation-time proxy, not live feedback qualification. Only 727/14,124 meet the provisional research uncertainty envelope; no bar/noise was relaxed. Full suite 6562 passed / 17 skipped / 8 xfailed; separate timing 4 passed + 1 XPASS; focused 60 passed. Saved `vehicle/velocity` is a forward-speed placeholder: course grading now uses explicit body-slip truth after estimation, never as input. Next: direct selected-camera capture/command epochs, plan-view/3D station conversion, uncertainty calibration and maneuver association before any shared writer activation. See `docs/plans/perception-lane-state-shadow-report-2026-12-06.md` and `data/reports/perception_lane_state_shadow_2026-12-06.json`. NN 0f248…, runtime config/controller/scorer and map/Unity-assisted steering remain unchanged. No new live drives. Overnight generated reports are outside this checkpoint.

**Historical O5 model promotion — 2026-12-05 22:45: PROMOTED; registered criteria MET.** Frozen round8 model is now the default `data/segmentation_dataset/checkpoints/segnet_best.pt`, SHA256 `0f248764299ab5b65d5db8b0acb3d07d88929d67bba312ac2cce3af1a641c261`, format `segnet_rgb_refine_v1`. All39 registered cases PASS in each screen state (78 unique cells), including every L/ACC/grade/rejection case, six base roads and five full I79 sections. Minimum Perception 99.6802; minimum scored layer 96.8959. All lane delivery>=99%, accuracy measured/coverage>=95%, zero collision/e-stop/lint FAIL. All warnings retained. Five paired April/candidate comparisons per regime (20 drives) PASS; two additional default-loaded probes PASS with no checkpoint override. Model/config/controller/scorer stayed frozen during qualification. Original H7 asleep recording remains INVALID after the19:49:42 remote-display wake; no rebucketing. Corrected harness fixture expectation is documented separately. No bars relaxed and no old miss rewritten.

**Activation and rollback:** Canonical runtime loader supports both versioned refined and raw-state April checkpoints; two preview tools now use it too, with four real CLI/image checks. Full suite: 6490 passed, 17 skipped, 8 xfailed, 151178 warnings in 162.79s (0:02:42); isolated timing: 4 passed, 6515 deselected, 1 xpassed, 174 warnings in 4.32s. April rollback: `--segmentation-checkpoint data/segmentation_dataset/checkpoints/segnet_legacy_5ff60c6f.pt` (SHA5ff60...). Master config unchanged (`ef016c...`). All80 qualified matrix/default-probe captures copied byte-for-byte to the production pool; original failures stay outside it. Report: `data/reports/o5_perception_model_promotion_2026-12-05.json`; original training: `data/reports/o5_perception_precision_2026-12-05.json`.

**Active work:** O4 joint station covariance and causal moving fusion after the completed actual-camera/visible-paint study; preserve boundary identity ambiguity through overlap. Common-path/all-writer physical exits and both-display qualification follow, then merges. Normal camera-led control stays on the existing release.

The user owns the OUTCOMES, their ORDER and each one's DONE WHEN. Claude decomposes an outcome into tasks (`docs/agent/tasks.md`), works them
autonomously, and reports at outcome boundaries. Every "done when" is written in gates the project already runs, so progress is checked
without asking. Read this file at the start of every session, before `tasks.md`.

## Operating model (confirmed 2026-11-21)

- **The user decides:** outcomes, order, done-criteria; anything that moves every baseline or the ODD (target speed, scoring weights, a new
  layer); anything outward-facing.
- **Claude decides and does:** the tasks under the active outcome — diagnose, fix behind a kill-switch, preregister criteria, A/B in BOTH
  cadence regimes, promote what passes, commit with honest confidence, keep `docs/agent/*.md` and this file current.
- **Guardrails (unchanged):** no tuning without a named defect; no track-specific fixes; every layer ≥ 95; both regimes; the nightly window
  (02:00–05:30) stays free of heavy work.
- **Report when:** an outcome's done-criteria pass; a decision is genuinely the user's; or ~1 working day on an outcome has not moved its
  done-criteria — escalate with what was learned instead of grinding. Every recommended step names the outcome it serves.

## Outcomes, in order

| # | Outcome | Done when | Status |
|---|---|---|---|
| **O0** | **Nightly results you can trust** | 7 consecutive nights: the test report is written; every REAL_BREAK also fails at normal CPU priority; the solve-timing tests run in their own pass | **DONE-CRITERIA MET 2026-11-28 02:28 on Claude's reading (7 / 7 nights) — for the user to confirm.** All three mechanisms in place (2026-11-21 13:05): deadline out of simulated time, suite in the wrapper, timing tests alone (0 failures on last night's 8 files under nightly conditions, 2 / 2 reps). Counting nights: **7 / 7** — 2026-11-22: report written (`PASS (5437 tests)`), 0 REAL_BREAKs, timing tests in their own pass (4 passed + 1 xpass); 2026-11-23: report written (`PASS (5592 tests)`), 0 REAL_BREAKs, timing tests in their own pass (4 passed + 1 xpass), all three jobs exit 0, no guard tripped (the guards' failure path has not run live), mail SUBJECTS right — the ACC mail's body tiles read 18 PASS / 3 WARN over a table of 19 / 2 (the agent's hand-typed count line; fixed 2026-11-23, the renderer counts the rows); 2026-11-24: report written (`PASS (5705 tests)`), 0 REAL_BREAKs, timing tests in their own pass (4 passed + 1 xpass), all three jobs exit 0, no guard tripped, each job log carries the mailer's sent line, ACC subject = heartbeat = tiles (13 PASS / 8 WARN of 21) — the ACC mail's Next-steps list put "H8:" on every action, as it had on 11-18, 11-22 and 11-23, and its changes section was empty on 11-23 and 11-24 (T-NIGHTLY-ACC-MAIL-NEXT-STEPS, fixed 2026-11-24 `dff5f76` / `ccb321d` / `7f14c8a`; not yet seen in a sent mail); 2026-11-25: report written (`PASS (5743 tests)`), 0 REAL_BREAKs, timing tests in their own pass (4 passed + 1 xpass), all three jobs exit 0, no guard tripped, each job log carries the mailer's sent line, ACC subject = heartbeat (18 PASS / 3 WARN of 21); the night's ACC report read by the committed renderer gives 2 actions, each under its own scenarios (H8; L3c, L3d), and a 39-line changes section — the sent mail itself was not opened. It was the first night on the recordings pool reduced by hand (01:16–01:31, 1144 files); the night's own prunes then deleted one input of the heading-slip fit (T-PRUNE-REFERENCE-SCAN-BY-STAMP, fixed 2026-11-25 `9c2c70b`); 2026-11-26: report written (5811 tests; 5784 passed in the parallel run, 2 FLAKY that pass alone), 0 REAL_BREAKs, timing tests in their own pass (exit 0), all three jobs exit 0, each job log carries the mailer's sent line, subjects = heartbeats (lateral 6 / 6 at delta 0.0 BY CONSTRUCTION — no fresh run for the third night, the 3-day trigger is due on 11-27; ACC 19 PASS / 2 WARN of 21, H8 and L3c). The two flaky tests read ONE module-scoped closed-loop run; the guard that keeps the wall clock out of simulated time (the first of O0's three mechanisms) was function-scoped and did not reach module- and class-scoped fixtures — 21 closed-loop runs in 11 files (fixed 2026-11-26 `b1b8f69`; the gap is verified, the night's own stall cannot be replayed: a sufficient mechanism, not a proven cause). The night's prunes deleted two recordings — one predicted by the day's replay (an expired citation), one displaced by the fresh H4 run (the replay assumes a static pool; that manifest row carries no `rule`). 2026-11-27: report written (5865 passed, 0 failed in the parallel run), 0 REAL_BREAKs, timing tests in their own pass (1 failure there — the NMPC solve-time budget test, 4 clean reproductions, FLAKY), all three jobs exit 0, each job log carries the mailer's sent line, subjects = heartbeats (lateral 6 / 6 at delta 0.0 with one fresh s_loop run; ACC 18 PASS / 3 WARN of 21 — H8, L3c, L3d); the 11-26 L2 pair did not recur on the first night of the session-scoped guard; both prunes deleted 0; 2026-11-28: report written (`PASS (5905 tests)`; 5905 passed, 0 failed in the parallel run), 0 REAL_BREAKs, timing tests in their own pass (4 passed + 1 xpass, exit 0), all three jobs exit 0, each job log carries the mailer's sent line, subjects = heartbeats (lateral 6 / 6 at delta 0.0 with one fresh highway_65 run; ACC 21 PASS / 3 WARN of 24 — H8, L3c, L3d — with C1–C3 and A1 fresh); the first prune deleted 0, the second one `autobahn_a1_steady` recording of 11-07 displaced from its track's newest three by the fresh A1 run. Outside this done-when: the ACC job passed L3 and L5 on pool recordings older than the 11-26 fixes, citing off-pool runs — flagged by the job itself. The REAL_BREAK clause has been vacuous on all seven nights (no REAL_BREAK to re-run at normal priority). NOT covered by this done-when: on 2026-11-22 the acc-sweep died on the usage limit and mailed `gate=PASS`, and process-health died 10 s in — fixed 2026-11-22 (`tools/nightly/run_guards.sh`, `6b27933`). Whether a night with a false mail from another job counts is the user's call; so is 2026-11-26 — counted here because the night classified its own two failures correctly, though it exposed a hole in the first mechanism |
| **O1** | **I-79 at 12 m/s, clean** (no traffic) | The 4 hardest stretches by the converter's `rank` (steepest grade, tightest curve, curve on a grade, longest descent) each pass 3 runs per cadence regime: every layer ≥ 95, 0 e-stops, 0 lint FAIL, `grade_speed_hold` / `standstill_rollback` PASS, climb / descent speed 12.00 ± 0.15 m/s, and no open defect filed against a corridor run | DONE-CRITERIA MET 2026-11-21 21:33 (Claude's reading; reported to the user) — gate run 20:30: 24 / 24 runs pass every measured criterion (4 stretches × 2 regimes × 3; overall 99.95–99.98, lowest layer 99.8, 0 e-stops, 0 lint FAIL / WARN, climb / descent 11.97–12.01). Last clause: the one item filed against a corridor run — `GROWING` on 3 runs at 0 points — was the scorer's (T-METRIC-OSC-GROWTH-AMPLITUDE) and is fixed; the 24 runs re-score identically with 0 `GROWING`. Not covered by the criteria: the stretches are not in the nightly sweep, so nothing keeps this true after today; lateral feedback is GT cross-track; every stretch starts on a 60 m level lead-in (O3) |
| **O3** | **Start anywhere** — on a curve, on a grade, or rolling (user's #4) | A section that starts on an arc or a grade spawns cleanly with no lead-in (no impulse, lint clean); a run starting at 12 m/s passes the same gates as one from rest; the corridor sections pass O1 without the 60 m lead-in | **Taken as CONFIRMED by the user 2026-11-25 ≈ 21:25** — "Do 2 now", in reply to the next step "Start O2, traffic on the corridor — once you confirm O3"; read as the confirmation (at the least a waiver of that gate — say so if it was neither). It does NOT answer whether the rolling start's first second on a tight arc is a defect or the accepted bound: that stays open and nothing was built for it. Was ACTIVE since 2026-11-21 21:45. **Clause 1 (clean spawn, no lead-in): criterion met on the evidence 2026-11-23 — for the user to confirm.** The ride-height start pose (`003cc59`) is the `start_av_stack.sh` default since 2026-11-23 10:53 (kill-switch `--spawn-at-ride-height false`), promoted by round 3 of its gate — rounds 1 and 2 each missed a preregistered criterion and stand (tasks.md T-UNITY-SPAWN-RIDE-HEIGHT-PROMOTE). 0.00 N·s of spawn impulse on all 20 verdict runs; the four I-79 sections started from their own first metre (`--start-distance 62`: the lead-in is still in the YAML, not driven) spawn clean in both regimes with lint 0 WARN / 0 FAIL, on a map seeded from Unity's station (`5c4b583`). Goldens re-registered on the pose. Shown again at O1's n and on a section FILE with no lead-in by T-O3-CORRIDOR-FIRST-METRE: 0.00 N·s on 30 of 30 runs, the file's own start on the R1591 arc at −3.74 % included (6 of 6). Caveat: `start_ground_truth.sh` is still on the legacy pose. **Clause 2 (a run starting at 12 m/s passes the same gates as one from rest): criterion met on the evidence 2026-11-25 15:31 — for the user to confirm.** Gate R1 of T-CAP-ROLLING-START, criteria committed before the runs (`61f0293`): L2 and L3 on `highway_3lane`, from rest and rolling at 12 m/s, both cadence regimes, 3 repeats — 24 of 24 PASS `lane_change_scenario_gate.py` with no WARN, lint `rolling_start_speed` PASS on all 24, no re-run. The rolling arm runs the same change sequence 19–20 s earlier (L3's abort included). **On a curve and a grade — gate R2, criteria committed before the runs (`a609331`), read 2026-11-25 19:58:** four corridor points (R343–R1592, −4.9 … +3.5 %), from rest and rolling at 12 m/s, both cadence regimes — 16 of 16 on O1's per-run criteria plus a start-peak bar, lint 0 WARN / 0 FAIL, no re-run; the rolling start peak is ≤ 0.069 m with no initial yaw rate applied (0.087 m in one earlier probe; bar 0.40 m), so none is built. Caveats: the start is a launch override (no track declares a rolling start); 12 m/s only; on a base-track arc only s_loop's R40 at its profile speed is read (gate R3, criteria first `a94360f`, 8 of 8 after one regime re-run: it passes, running 0.22–0.24 m wide in its first second — defect or accepted bound is the user's call) and nothing tighter; L2, L3 and four corridor points only — not the base tracks or the ACC set; "awake" was the mixed cadence pattern (regular-50 ms fraction 0.38–0.72). **Clause 3 (sections without the lead-in on O1's gates): criterion met on the evidence 2026-11-23 14:12 — for the user to confirm.** Gate T-O3-CORRIDOR-FIRST-METRE, criteria committed before the runs (`3485f8d`): the four sections from their own first metre (`--start-distance 62`) at O1's n — 3 runs per cell, both regimes, 24 of 24 (16 new + the morning's 8) — and km37 regenerated with NO lead-in in the file (`i79_nb_km37_rolling_noleadin`), 6 of 6: every layer ≥ 99.75, 0 e-stops, lint 0 WARN / 0 FAIL, climb / descent 11.97–12.00 m/s, every run ending at the path's end. Caveats: the other three sections were not regenerated without their lead-in (their first metre was driven, not their file); "awake" was the mixed cadence pattern (regular-50 ms fraction 0.41–0.55); four observations filed open, none a missed criterion (T-LINT-MAP-ODOMETER-KSTEP-GRID, T-LONG-LAUNCH-OVERSHOOT, T-SCORE-CORRIDOR-CURVE-LABELS, T-CADENCE-PATTERN-NOT-RECORDED). Player rebuilt 2026-11-22 |
| **O2** | **Traffic on the real road** | On corridor sections, both regimes: following, hard brake and uphill stop-and-go pass the ACC gates; pass / abort / return pass `lane_change_scenario_gate.py` | **MET — confirmed by the user 2026-12-02 ("All")**; done-criteria read 12 / 12 cells on 2026-12-01 19:27 (gate round 2). Active 2026-11-25 21:25 → 2026-12-02. Also landed under it: the lead-aware lane-change guard (promoted `f03d76a`, its ODD change accepted by the user 2026-12-02). Round 2 ran 18:52–19:27 on the user's "Go" (12-01), criteria committed before the first drive (`0d201d4`): the same six corridor scenarios × display awake / asleep on the corrected lane-change measurement (`9060ead`), 16 verdict drives — the two awake lane-change cells three times each, all three must meet — each the first and only attempt. Every drive: no contact, no e-stop, lint 0 FAIL · 0 WARN, every scored layer ≥ 99.0; the return's lateral accel p95 0.74–0.84 m/s² against the 0.98 WARN bar; the abort 0.10–0.14 m beyond its planned turnaround against 0.20 m. Not shown by it: these 16 changes read under the bar on the old measurement too, so round 2 does not by itself prove the correction is what rescued round 1, which stays NOT MET on record. Five choices of mine define "passed" and are unconfirmed (tasks.md, round 2 RESULT). **Gate round 1 ran 2026-11-30 15:00–15:26: NOT MET — 11 of 12 cells met every written criterion; one missed one.** Six corridor scenarios × display awake / asleep, one drive per cell, criteria committed before the first drive (`c96777a`). All twelve: no contact, no e-stop, lint 0 FAIL · 0 WARN, every scored layer ≥ 99.0. The miss: pass + return, display awake — the car's lateral accel p95 on the return read 1.045 m/s² against a WARN bar of 0.982 that I wrote into the criteria (FAIL line 1.064, budget 1.177). The miss stands; the cell was not re-driven. Diagnosed afterwards with no new drive (T-LC-OVERHEAD-RULER-POSE-CLOCK): ≈ 0.21 of the 1.045 is the ruler differentiating a physics-clock pose against the render-clock stamp — on the pose's own clock the return reads 0.833; a smaller real awake / asleep difference may remain, not diagnosed. Round 2 followed on the user's go (head of this cell); whether that WARN bar is the bar the user wants is still open. Earlier history of this row: Four non-verdict probes (one run each, display awake, scenario files outside the repo) ran end to end on the first attempt: pass + return on km 37 99.5, both changes successful; uphill stop-and-go on km 53 with the passing lane occupied 100, TTC min 3.20 s; a braking lead on km 3 with passing not permitted 100, TTC min 5.65 s. With the passing lane free the car passed the stop-and-go lead 7 s after launch and that change ran over its lateral budget (path p95 1.31 vs 1.17 m/s²): the path was sized at a speed target that was still ramping — **FIXED 2026-11-26** (`ae3c834`: the change is sized from the lead-free settled target; `7cd6df7`: the planner's "in lane" point is derived from the lane and body widths, 0.649 of the path, not a wrong 0.58). Confirmed on that probe and on L2 / L3 / L5 in both regimes — one run per cell, not a gate. **Open (T-LC-IN-TIME-BRAKING-LEAD):** behind a lead that brakes during the change the car is in the new lane after 7.58 s (awake) / 6.97 s (asleep) against the scorer's 6.0 s — the planner assumes the commit speed holds. Kept out of the gate by design: stop-and-go is gated as a FOLLOWING test with the passing lane occupied, the pass from cruise. Also open before a gate (tasks.md): **T-LC-STALE-HOLD-DURING-CHANGE** — in the corridor's passing lane the lane-line check is stale on every frame with two lines detected and the speed target then follows the car's own speed (it failed one of four abort runs, 2026-11-29; since `ecd64a4` a switch turns that rule off wherever the car steers on the map lane — it ships on today's behaviour; with it on, C4 and C1 pass in both display modes with the rule on 0 % of frames, one run per cell, not a gate; turning it on is the user's decision); and finding 9 — the lead-rebuilt speed profile adds the range rate where the ACC controller subtracts it (read in the code, not reproduced). Probes at HEAD (2026-11-26 evening, 11-27): pass + return from cruise, stop-and-go with both lanes occupied and the no-passing hard brake each read as predicted in BOTH display modes, one run per cell (99.4 / 99.5, 100, 100; lint clean). **In the repo since 2026-11-27 (`28f7b9e`):** three corridor scenarios — C1 pass + return, C2 stop-and-go with the passing lane occupied, C3 hard brake with no passing — their overlay and a corridor table for the lane-change judge. Launched from the repo files they hold in both display modes, one run per cell (C1 judge PASS 99.5 / 99.5; C2 100, TTC min 3.17 / 3.10 s; C3 100, TTC min 5.64 s); their first unattended night (2026-11-28, display asleep) passed on all three — C1 judge PASS with both changes successful, C2 100 with TTC min 3.16 s, C3 100 with TTC min 5.67 s, lint 0 FAIL / 0 WARN, each judge re-run by hand on the night's file; one sample each, not a gate. **In the repo since 2026-11-29 (`28d6505`):** C4 abort (km 37) and C5 brake to a stop (km 3 descent), with C4's judge table. Launched bare 08:50–08:58 in both display modes, one run per cell, not a gate: the abort is correct in both (turn-back 1.10–1.15 s after the commit, 0.38 m toward the line, body stays in lane) and C5 meets its `Expected:` line in both (TTC min 3.14 s, no contact). **Two misses:** C4 awake FAILED its table — after the abort and a successful second pass the car lost speed in the passing lane (median 9.0 m/s, SpeedCompliance 69.0, no return: T-LC-STALE-HOLD-DURING-CHANGE); C5 asleep came to rest 1.80 m behind the stopped lead with one near-miss event (Safety 85.0: T-ACC-STANDSTILL-GAP-CREEP — 3–7 short throttle pulses after the first standstill on every stop read). **Both fixes approved by the user 2026-11-29 11:45 ("Continue thru the steps").** The passing-lane switch is ON by default since 12:24 (`acfeebe`) after a twelve-run check on the new setting (no side effect; one criterion of mine mis-written, see tasks.md). The creep at a stop is FIXED (`b4d3fc2`, 2026-11-29 night). Steady following is in the repo as C6 (`252fff7`, 2026-11-30) and the gate criteria were committed before the drives (`c96777a`); the gate's reading is at the head of this cell. Synthetic `highway_3lane` remains the only proven case |
| **O5** | **Perception that holds on real roads** | Perception ≥ 95 on every track and scenario with no report-only exemption — the 3-lane L set, rolling terrain, arcs | **REGISTERED DONE-CRITERIA MET 2026-12-05 22:45.** Refined model0f248... promoted;39/39 awake +39/39 asleep, all scored layers>=95, no collision/e-stop/lint FAIL; original warnings/invalids retained. Offline paint IoU92.02%, worst-source left recall83.06%. Map/GT-assisted simulation, same scenery. `data/reports/o5_perception_model_promotion_2026-12-05.json`. |
| **O4** | **Routing: take an exit, merge** | The car reaches the exit lane before the gore in N / N runs in traffic, both regimes; an on-ramp merge passes the lane-change gate | **IN PROGRESS: topology/passive intent and connected geometry/quarantined frame handoff implemented; no branch driving. Actual-rig paint and joint moving-junction perception validated in shadow. Next: shared physical branch path/collider and all-writer physical exit qualification before merges. Camera-feedback prerequisite qualified/default; follow `docs/plans/o4-exits-onramps-master-plan-2026-12-06.md`.** (corridor stages 4–5: lane count varying along the road, mandatory change for an exit) |

**Why this order:** O1 before O3 — "clean before we roll to four" (user, 2026-11-20). O3 before O2 — traffic scenarios are cut from anywhere on
the corridor. O5 before O4 — exits and the 3–4-lane stretches near Pittsburgh depend on reading lanes.

## Later (user decision 2026-11-20: after the corridor works)

- **Speed above 12 m/s** — blocked by T-LMPC-1HZ-MODE-AT-18 (the 18 m/s margin probe leaves the road on R300 / R500).
- **Scenery** — a generated decoration layer (design rule in tasks.md T-CAP-REAL-CORRIDOR-I79). *Open decision for later:* scenery before the
  O5 retrain puts it in the training set; after means retraining twice.
- **City / suburbs with route-to-track.**

## Outcome log

- 2026-12-06 — User authorized the camera-feedback integration before O4. Source audit and raw-point/map geometry proof advanced; no steering promotion, speed/scoring change or redefinition of O5. Phase0 packet records the remaining course/age/uncertainty and maneuver gates.

- 2026-11-21 — roadmap restated as outcomes O0–O5 and confirmed. Done before it: corridor stage 1 + 1b (two I-79 sections, both regimes),
  T-LONG-GRADE-HUNT promoted, T-TEST-WALL-CLOCK-DEADLINE, T-NIGHTLY-SUITE-IN-WRAPPER.
- 2026-11-21 15:44 — O1: T-PERC-LANE-WIDTH-ON-GRADE promoted (km 37 Perception 95.1 → 100.0); T-PERC-SINGLE-LINE-FALLBACK filed under O5.
- 2026-11-21 20:30 — O1 gate: 24 / 24 pass every measured criterion in both regimes. Second look: lint `track_end_reach` could not find
  corridor track files (fixed, now PASS 24 / 24); 4 asleep runs had host hitches under the legacy bound (absorbed); 3 `GROWING` flags are the
  scorer's amplitude-blind growth test on a position-locked mm envelope (T-METRIC-OSC-GROWTH-AMPLITUDE, open).
- 2026-11-21 21:33 — O1 last clause: the growth label now needs a ≥ 10 mm last window (promoted on six preregistered criteria, whole pool, goldens
  zero delta). The 24 gate runs carry 0 `GROWING`, scores unchanged. The end-peak divergence rule was NOT promoted (window-grid phase;
  T-METRIC-OSC-GROWTH-END-ANCHOR, serves O0 and the later speed outcome). O1's done-criteria read as met; O3 is next in the confirmed order.
- 2026-11-21 21:45 — the user accepted the O1 report and said to continue: O3's Unity C# half (spawn on an arc or grade, rolling start), the
  corridor in the nightly one stretch per night, and the first counted O0 night (2026-11-22). None of the three has started; no C# was touched,
  so tonight's nightly runs on the validated 2026-11-20 player.
- 2026-11-22 23:45 — O3's spawn defect read and measured: not the arc — every start puts the chassis box 0.50 m inside the road. Fixed behind an
  arm (`003cc59`): 0.00 N·s on 18 starts where the legacy start reads up to 231 kN·s on a section's own first metre. Not promoted: asleep 8 s
  probes only, and today's goldens are on the legacy spawn. C# WAS touched: tonight's nightly runs the rebuilt player on the legacy arm, which
  reproduces the previous player to the digit on three starts. O0: the score floors (never enforced per layer until today) and the steering-sign
  test were repaired; O0's count is unchanged at 1 of 7.
- 2026-11-23 05:50 — O0: night 2 of 7 read clean. O3: the two lint rulers behind round 1's miss fixed; round 2 preregistered before its runs.
- 2026-11-23 08:22 — O3: the spawn arm's round 2 is NOT promoted. The arm itself is clean everywhere it was asked (0.00 N·s on 12 base cells, 14
  ACC scenarios and 8 full-length section starts; every preregistered score band held on the first two), but the first full-length runs from a section's own first metre showed that
  the stack's map stays at the YAML's start when the launcher moves the car: 52 m behind for the whole run, no track-end stop, an e-stop on
  km37. That is clause 3's defect, found by clause 1's gate. The preregistered rule was all-or-nothing, so the default stays legacy.
- 2026-11-23 09:18 — O3: the seed is fixed in the base behind a kill-switch (`5c4b583` — a start the launcher moves seeds the map odometer from Unity's
  first-frame station; an unmoved start keeps the YAML's) and the track-end lint judges both stations (`f1cd618`). A 40 s probe from 62 m
  confirmed the launch path before anything was preregistered. Round 3's criteria are committed: stage B again on the criteria it missed,
  plus a seed criterion; a new stage for the seed rule on the six base tracks. No verdict run yet.
- 2026-11-23 10:33 — O3: round 3 passes every preregistered criterion. From a section's own first metre the car now spawns clean, the
  stack's map starts where the car is (seeded from Unity's station), the run ends at the path's end by the geometry stop, and the
  lint is clean — 8 of 8 across both cadence regimes; the six base tracks read as before (12 of 12). The same eight runs are the
  first clause-3 reading and meet O1's criteria at n = 1. Stage D (the default) follows.
- 2026-11-23 10:53 — O3: the spawn arm is promoted. Every run launched by `start_av_stack.sh` now starts at static ride height with no
  spawn impulse, and the goldens are re-registered on that pose (99.3–100, within 0.03 of yesterday's). Clause 1's criterion is met
  on the evidence at n = 1 per cell — yours to confirm. Left in O3: clause 3 at O1's n and with a section regenerated without the
  lead-in; clause 2's C# half. Tonight's nightly is the first on the new pose.
- 2026-11-23 14:12 — O3: clause 3 read at O1's n. From each section's own first metre the car passes every O1 criterion on every run —
  24 of 24 across both cadence regimes (16 new runs + this morning's 8) — and a section whose file has no lead-in at all, starting on an
  arc on a −3.7 % grade, does the same 6 of 6 with no spawn impulse. The criteria were committed before the runs (`3485f8d`); none was
  missed. Clauses 1 and 3 are yours to call. Filed, not fixed: a lint reading with thin margin, a launch overshoot present on every
  corridor start since at least 11-21, scorer labels on clean runs, and that "awake" in the runs we keep is a mixed frame pattern no tool
  reports. Left in O3: clause 2's C# half (a start at 12 m/s).
- 2026-11-24 06:04 — Night 3 of 7 read (O0): the report was written, no REAL_BREAK, the timing tests ran alone, all three jobs ran to their end and each
  logged its mail as sent. It was the first night on the ride-height start: five ACC re-seeds ran on it (no spawn impulse, G2 on its grade
  included); the lateral sweep scored the six goldens against themselves, so it sampled nothing new. The analyze and lint headers now print
  the cadence pattern beside the median dt (`b23def7`). Read over the pool: "awake" is a mixed frame pattern on 783 of 785 recordings, and
  the unattended nights have run a third, slower cadence since 11-08 that the six lateral base tracks have five samples of at today's
  budget. At today's budget the lateral numbers do not separate by pattern where both are sampled; a regular awake loop (the 11-07 weave's
  condition) has no sample there, so that effect is neither confirmed nor refuted on today's loop. Filed, not fixed: the third cadence, the
  sweep sampling nothing new, five L verdicts turned WARN by a new lint key, and the ACC mail's Next-steps list. Yours to decide: the
  wording of the cadence rule in CLAUDE.md, and whether the nightly should spend a run per night on a lateral track regardless of daytime runs.
- 2026-11-25 06:15 — Night 4 of 7 read (O0): the report was written, no REAL_BREAK, the timing tests ran alone, all three jobs ran to their end and each
  logged its mail as sent. Lateral sweep 6 / 6 at delta 0.0 — the six goldens against themselves for the second night, so nothing new was
  sampled; ACC gate PASS, 18 pass / 3 warn (H8, L3c, L3d, all standing). It was the first night after the recordings pool was reduced by hand:
  the disk had reached 97 %, and 189 GB became 35 GiB. The night's own retention then deleted one input of a test, because it kept a recording
  only when the full file name was literal in the repo. Fixed (`9c2c70b`): the eight more inputs due in the 11-26 prune stay. Filed, not
  fixed: nothing bounds the pool between prunes, and each night's second prune overwrites the first one's manifest. Yours to decide: how the
  pool is bounded (T-RECORDINGS-POOL-NO-SIZE-BOUND), and whether a night whose own prune removed a test input counts.
- 2026-11-25 15:41 — O3: clause 2 read. A drive can now start at speed (`ff73d8b`): the stack asks for the speed once it has its first frame and Unity
  applies it once — a velocity given at spawn would roll 350 m unsteered through the 29 s model load. Gate R1, criteria committed before the
  runs (`61f0293`): L2 and L3, from rest and rolling at 12 m/s, both regimes, 3 repeats — 24 of 24 pass the lane-change gate with no WARN, and
  the rolling runs are the same scenario 19–20 s earlier. With clauses 1 and 3 (11-23), all three of O3's clauses now read as met — yours to
  confirm. Not covered: a rolling start on a curve or a grade, another speed, a track that declares it in its own file. O0: the recordings
  pool is bounded and each prune writes its own manifest (`6a4a0f2`, `4a3b71c`, `475fc32`); the count stays 4 / 7 — night 5 had not run.
  Yours to decide: whether the traffic scenarios should start rolling in the nightly.
- 2026-11-25 20:02 — O3: clause 2 read on a curve and a grade. Gate R2, criteria committed before the runs (`a609331`): four corridor points
  (the tightest arc R343, grades −4.9 … +3.5 %), from rest and rolling at 12 m/s, both regimes — 16 of 16, no re-run. With no initial yaw rate
  the rolling start peaks at ≤ 0.069 m and 0.66°, so the yaw-rate kick I proposed is not built (no named defect). Twelve probes first found a
  lint ruler defect — the odometer check anchored a plan-view comparison at a 3-D station — fixed in `cc31bd9` before the criteria were
  written; it removes a WARN, not a caveat: the stack's seed was right. Not covered: any arc tighter than R343 (every base-track curve),
  another speed, a declared rolling start. O0 unchanged at 4 / 7 — night 5 had not run. Yours to decide: confirm O3; whether a moved-start
  launch should be tagged as an experiment.
- 2026-11-25 21:07 — O3: the rolling start read on a tight base-track arc, clause 2's remaining bound. Gate R3, criteria committed before the
  runs (`a94360f`): two points inside s_loop's R40 arcs, from rest and rolling at the profile speed there (6.86 m/s), both regimes — 8 of 8
  after one re-run (an awake launch that recorded the asleep cadence; by the rule it counts in neither cell). The start passes every gate a
  standing start passes, but it is not as clean as on the corridor: in its first second the car runs 0.22–0.24 m wide (bar 0.40 m; from rest
  ≤ 0.06 m) with a steering peak near twice the settled value. What that second contains is measured, its causes are not separated, and
  nothing was built. O0: a launch that moves the start point is now tagged as an experiment (`d82fde5`), so a moved-start run cannot become a
  track's nightly sample; the count stays 4 / 7 — night 5 had not run. Yours to decide: confirm O3; whether that first second on a tight arc
  is a defect to fix before O2 or the accepted bound.
- 2026-11-25 21:52 — O2 started on your "Do 2 now" (read as confirming O3; the first-second question on a tight arc stays open and nothing was
  built for it). Four trial drives with traffic on I-79 sections — not a gate, one run each, screen awake: the car passed a slow car and returned
  on km 37 (99.5, both lane changes clean); followed a stop-and-go car up the km 53 climb with the passing lane occupied (100, closest approach
  3.2 s time-to-collision, no roll-back); held behind a braking car on km 3 where the test forbade passing (100). With the passing lane free it
  passed the stop-and-go car 7 s after setting off, and that lane change ran harder than its limit (1.31 against 1.17 m/s²): the manoeuvre's
  length is set from a speed target that is still rising just after launch. Named, not fixed. Nothing is proven on the corridor yet — before a
  gate: scenario files in the repo, a corridor answer sheet for the lane-change judge, an abort case, both display modes. Yours to decide: how a
  following test keeps the car behind its lead where passing is allowed (occupy the other lane — recommended — or declare the section
  no-passing); fix the launch sizing before the gate (recommended) or keep it out of the gate's reach.
- 2026-11-26 19:40 — Night 5 (O0): the count moves to 5 / 7. The test report was written (5811 tests), nothing was classed as a real break, the timing
  tests ran in their own pass, and all three jobs exited 0 and mailed the right subjects. Two tests failed in the parallel run and passed alone:
  both read one shared simulated drive, and the guard that keeps the computer's clock out of simulated time did not cover drives shared across a
  whole test file — 21 of them, in 11 files. Closed the same day (`b1b8f69`). The hole is verified; that night's stall cannot be replayed, so it is a
  sufficient cause, not a proven one. Lateral sweep 6 / 6 with no change — by construction: it re-read the same recordings for the third night, and a
  fresh run is due on 11-27. ACC sweep passed, 19 of 21 with two warnings (H8's tracking score, on its seventh confirmation run; a lint warning on L3c); L3d's standing
  warning did not reproduce. The clean-up deleted two recordings: one I had predicted (its citation expired), one I had not (the night's fresh H4 run
  pushed an 18-day-old recording out) — my replay assumes no new recordings, and now says so. Yours to decide: whether this night counts, since it
  exposed a hole in one of the three mechanisms the count rests on. I counted it: the night's own classification of the two failures was right.
- 2026-11-26 19:40 — O2, the five steps you approved: 1, 2 and 5 are done; 3 and 4 are not started. (1) The short lane change after launch is fixed: the
  manoeuvre is sized from the settled speed the road allows, not from a target that is still rising (`ae3c834`). Checking that fix exposed a second
  defect — the planner judged "in the new lane" at 58 % of the manoeuvre where the true point for this car and lane is 65 % — also fixed (`7cd6df7`),
  and a mistake in my own new check was corrected (`cad074c`). Both display modes, one drive per case, not a gate: the L2 / L3 / L5 lane-change tests
  pass. My prediction for the stop-and-go trial missed. I expected the car to wait, or to pass cleanly; it passed and reached the new lane late —
  7.6 s and 7.0 s against a 6.0 s limit — because the planner assumes the car keeps its speed while the car it is leaving was braking. With the
  corrected 65 % that trial scored WORSE than before it (lane score 77 / 79, was 80 / 100). That defect is open and I recommend leaving it open for
  now: a correct fix needs the other car's deceleration, which the simulator reports in 1 m steps. On "what do you recommend" I answered: let the car
  wait behind anything slower than about 15 mph, and build low-speed passing together with exits and merges (O4). I went on that basis — say so if you
  want it inside O2. (5) The 10-point Control deduction on the stop-and-go trial was the scorer, not the car: it compared one controller's error
  signal with a command a different controller wrote, inside a lane change. It is gone with fix (1); the scorer keeps the flaw — named, not changed,
  because a scoring change needs a replay over the pool and your say. Two things found on the way, both yours to schedule: on the two-lane road the
  lane-line check goes "stale" two to four seconds into a lane change and stays so after it (all six such corridor drives I read; the pass from
  cruise still scores 99.5; cause not established), and one line of the speed planner appears to ADD the closing speed of the car ahead where it
  should subtract it — read in the code, not reproduced.
  (3) and (4) wait for daytime: new scenario files join the 04:00 sweep the night they land, and each should be probed first.
- 2026-11-27 11:43 — O2: three of the four corridor trials now read clean with the display awake AND asleep, one drive each — the pass and return from
  cruise (99.4 / 99.5, two successful lane changes each time), stop-and-go uphill with both lanes occupied (100, closest 3.1 s to the car ahead,
  no rolling back), and the hard brake on the no-passing descent (100). Each matched what I said before looking. Not a test with a verdict yet:
  the scenario files are still outside the repo, there is no abort trial and no harder brake. The fourth trial — a braking car beside an open
  lane — stays open by design. O0: night 6 read, 6 / 7 — no real break, both sweeps passed, nothing deleted. One thing to know: the ACC job
  passed two lane-change scenarios on recordings older than the 11-26 fixes, leaning on my daytime runs; it said so itself.
- 2026-11-27 13:25 — O2: the three corridor trials are now in the repo and in the nightly run (`28f7b9e`): a pass and return from cruise,
  stop-and-go uphill behind a queue in both lanes, and a hard brake where passing is not allowed. Started from the repo files with the display
  awake and asleep, each did what its header asks, one drive each (99.5, 100, 100). Tonight's run drives them unattended for the first time
  and spends three of its five fresh drives on them. Not a test with a verdict yet: no abort trial, no harder brake, no criteria committed —
  that is the next step and it is not started. One correction of mine: the "measured jerk" I had flagged as high on stop-and-go was the wrong
  line of the report; on the line the ACC bar is set against it reads 2–3 against a bar of 6. Two things are yours to confirm: the stop-and-go
  trial keeps the car in lane by filling the passing lane with a second car (rather than forbidding the change), and the pass's warning bar
  is now a fraction of each change's own budget.
- 2026-11-27 18:28 — O2: the two trials the corridor still lacked were tried from scratch files, once each with the display awake and asleep (four
  drives, 18:09–18:15; not a test with a verdict, nothing added to the nightly). Abort on km 37: the car starts to pass, the car behind in the passing
  lane speeds up, and 1.15 s later the car turns back having moved 0.37 m toward the line; it never leaves its lane, passes for real 9.7 s later and
  returns. Same numbers in both display modes, and the highway abort table reads PASS on it. Brake to a stop on the km 3 descent: no contact, closest
  1.9 m, time-to-collision never under 3.1 s, no roll-back, and the braking-delivery check the 3 m/s brake could not exercise now runs and passes in
  both modes. Four of the predictions I gave you beforehand missed: the abort's sideways travel (0.37 m; I said 0.40–0.80), the radar gap at the
  commit (45.5 m; I said 46–52), the deepest braking demand on the approach (−1.29 m/s²; I said −1.4 to −1.6), and "held still after the stop". That
  last one is a new observation, named and not fixed: after it first stops the car is half a metre short of its standing gap and closes it in three or
  four short throttle pulses (up to 0.6 m/s, braking demand to −2.5 m/s² on the descent). The same pulses are in the one nightly stop-on-grade drive I read, so this is probably how every stop behind a stopped car ends today — inside
  every bar (T-ACC-STANDSTILL-GAP-CREEP). Two readings that looked like trouble were
  the rulers: a report line labelled "IDM sign changes — hunting" counts noise in the gap of a car standing at its target, and my probe's "median
  speed" straddled the stop. Yours to decide: may the corridor's "harder brake" be a brake to a STOP (my recommendation — it is the only form that
  exercises the delivery check, and it adds holding still on a descent), and is the creep at a stop a defect to fix before the O2 gate or an exposure
  the gate states (my recommendation: state it, fix it under its own task).
- 2026-11-28 11:25 — Night 7 read. Nothing failed: 5905 tests passed and none failed, the six lane-keeping tracks are at their baselines (one re-driven last
  night, one the night before, four not re-driven since 11-23), and the traffic sweep is 21 PASS, 3 WARN, 0 FAIL of 24 — the three warnings are the
  standing ones. The three I-79 traffic scenarios passed on their first unattended night; I re-ran each judge on the night's recording and the
  numbers agree with the report and with the daytime runs. O0: this is the seventh consecutive night that meets its done-when on my reading.
  Yours to confirm, with two nights you may not want to count: 11-22 (another job mailed a false PASS) and 11-26 (two tests failed only in the
  parallel run and exposed a gap in the first mechanism, fixed that day). On all seven nights the "every REAL_BREAK also fails at normal
  priority" clause had nothing to test.
- 2026-11-29 09:33 — O2: the abort and the brake-to-a-stop trials are now in the repo and in the nightly run (`28d6505`), and each was driven
  once with the display awake and once asleep (four drives, not a gate). The abort works every time: the car starts to change lanes, sees
  the car behind accelerate, and turns back inside its own lane. Two things did not hold. (1) In one of the two abort drives the car, after
  it later passed, lost speed in the passing lane and never came back right. Whenever it drives in the left lane of the real road its
  lane-line check rejects what the camera pairs, and a "don't accelerate when blind" rule then sets the speed target to the car's own
  speed; that time the planner overshot downward and the car coasted to 4.8 m/s on a climb. The car is not blind there (it steers on the
  map lane), so the rule should not apply — the same repair was made to a sibling rule on 11-15. Named T-LC-STALE-HOLD-DURING-CHANGE.
  (2) With the display asleep the stop ended 1.80 m behind the stopped car after a third small creep — inside the 2.0 m near-miss line, no
  contact (T-ACC-STANDSTILL-GAP-CREEP). Both need your decision: fix before the gate (my recommendation for both) or state as known
  exposures. No gate criteria are written until then. Night 8 (11-29) was clean.
- 2026-11-29 11:00 — O2: the repair for the passing-lane speed loss is built and tried, not switched on. A switch now turns the "don't accelerate
  when blind" rule off whenever the car steers on the map lane (`ecd64a4`); it ships set to today's behaviour. With it on I drove the abort
  and the pass-and-return trials once each with the display awake and asleep: the rule no longer touches the speed target (0 % of frames,
  against 84 % on the drive that failed this morning), the car holds 12 m/s in the passing lane, returns right, and all four drives pass.
  Twelve more drives on the six everyday tracks score within 0.1 of their references — but the camera's lane lines never went stale
  there, so those show the switch does no harm, not that it acts. A new check names the rule whenever it sets the speed; until the switch
  is turned on it reads WARN on the two passing trials, so tonight's report will show more warnings than last night's three. Yours to
  decide: turn the switch on before the O2 gate (my recommendation — I would first drive the uphill-following and lane-change sets with
  it) or keep the rule and state the exposure. The creep at a stop is unchanged and still needs your decision.
- 2026-11-29 12:34 — O2: the passing-lane speed repair is switched on (`acfeebe`), on your "Continue thru the steps". Before turning it on I
  drove twelve check drives on the new setting — uphill following, the stop on the hill, stop-and-go, the two highway lane-change trials
  and the corridor's first minute, each once with the display awake and once asleep. All twelve score within 0.1 of their references,
  with no warnings from the recording checks, no emergency stop and no contact. One criterion I wrote beforehand was missed, and it was
  my wording, not the car: "every layer ≥ 95" cannot be met on the two lane-change trials, where the camera layer reads 71–77 on either
  setting (the known multi-lane camera limit). The camera's lane lines never went stale on those twelve drives, so they show the switch
  does no harm; that it works rests on this morning's four corridor drives. Found while tracing it: the old rule also capped the top
  speed of the following controller, not only the cruise target. Next: the creep at a stop, then the written gate criteria, then the gate.
- 2026-11-30 00:16 — O2: the car no longer creeps toward a stopped lead. Before, after stopping it edged forward in 2–7 small hops (up to
  1 m in total, once close enough to count as a near-miss); now it stops once — about 2.7–2.9 m back on the corridor — and stands: it
  moved 2–4 mm in up to a minute, with the display awake and asleep. The first set of five confirmation drives did not pass the criteria
  I had written, and it is recorded that way: two of those criteria were reading sensor noise and a checker's blind spot, not the car. I
  fixed both rulers, wrote the criteria again before driving, and the second set passed on all five. The full test suite then caught a
  fault in the offline test harness (not in the car), fixed in the same commit. Not tested on the road: pulling away again behind a lead
  that drives off — that is offline only. Next: the written gate criteria, then the gate.
- 2026-11-30 15:45 — O2 gate, first round: **not met — 11 of 12 trials passed everything I wrote down beforehand; one missed one line.**
  Twelve drives on the three I-79 sections — six situations, each with the display awake and asleep: following at a steady distance, a
  lead that brakes hard, stop-and-go uphill, braking to a full stop behind a stopped car, passing and returning, and breaking off a pass
  when a faster car comes up from behind. On all twelve: no contact, no emergency stop, no warning from the recording checks. The one
  miss: on the pass-and-return trial with the display awake, the sideways acceleration measured during the return read 1.05 m/s² against
  a caution line of 0.98 that I had written in (the hard limit is 1.06, the comfort budget 1.18). By the rule written before the drives a
  miss stands, so I did not drive it again. Looking into it afterwards, with no new drive: about 0.2 of that 1.05 comes from how the
  measurement is taken, not from the car. The simulator moves the car every 20 ms, but each position is time-stamped by the display
  frame, up to 20 ms later, and that jitter shows up as sideways acceleration that is not there; measured on the position's own clock
  the same return reads 0.83. A smaller real difference between display-awake and display-asleep may remain — one drive per trial cannot
  tell. Three choices inside this gate are mine and you have not confirmed them; that caution line is one. Not tested, as written before
  the drives: the unattended night, more than one drive per trial, dense traffic, a pass on a curve. Next, on your go: correct the
  measurement (it also feeds a scored number), write the criteria again, and drive a second round.
- 2026-11-30 16:00 — O0, the one standing nightly caution (the catch-up scenario "H8"): **my recommendation from last night was wrong
  and is withdrawn; the decision is still yours, with better numbers.** The caution says the car took 39.6 s to settle behind the lead,
  against 20 s allowed. Checked again on the same recording, no new drive: the lead is seen from the first moment, 185 m ahead with the
  car standing still, and from there the fastest any car could reach the settling distance is 25 s. The caution can never clear, however
  the car drives. Last night I recommended moving the lead further away so the car meets it late, in the curve. That does not work — the
  radar sees 250 m and has no per-scenario setting, the catch-up from 250 m still takes 27 s, and the curve on that road is too gentle
  to slow the car at this speed, so the situation I wanted to test would not have happened there either. What I now recommend: measure
  how much longer than the physical minimum the car takes, and keep the 20 s allowance for that. Tried on the 24 freshest
  following-a-car recordings, without changing anything: three readings change (H8 and the two corridor passing trials, all of which
  start far behind) and 21 stay exactly as they are; H8 would pass. It changes a scored number, so I have not made the change. One real
  gap came out of this and is written down: no scenario has the car following a lead through a curve tight enough to limit its speed.
  Not tested: no new drive, display awake not sampled for H8, the corrected measurement exists only as a trial calculation.
- 2026-12-01 18:50 — O2, before the second round of the gate: **the sideways-acceleration measurement is corrected; nothing about the
  car changed.** You said go. The simulator moves the car every 20 ms, but each position was time-stamped by the display frame, up to
  20 ms later, and the measurement read that jitter as sideways acceleration. It now times each position on the 20 ms step it was
  computed on, with the old behaviour one setting away. Checked three ways on recordings we already have, no new drive: a made-up car
  placed exactly on the planned path used to read up to 0.23 m/s² more than the path itself, and now reads within 0.01 on all 205 lane
  changes in the pool; all 545 usable recordings show the 20 ms pattern; and no production recording's score moves. The lane change that
  missed the caution line in round 1 reads 0.83 on the corrected measurement, against the line of 0.98 — but round 1 stays "not met":
  re-reading an old drive is not a new verdict. One finding for you to decide, not acted on: the extra room the planner leaves for
  lane changes (it plans the path as if the car needed 50 % more sideways acceleration than the path) was sized with the old
  measurement. Measured properly the car needs 3–5 % more on a typical lane change and 26 % at most. Shrinking the reserve would make lane changes about 7 % shorter; I
  recommend leaving it until higher speeds need it. Still open: with the display awake the corridor's return reads a little higher
  than asleep, from one drive each — round 2 drives those three times to see whether that is just spread. Not tested: a lane change
  late in a long drive (only simulated), any new drive on the corrected measurement.
- 2026-12-01 19:51 — O2, the second round of the gate: **all twelve trials passed every written criterion — I read O2's done-criteria as
  met; that call is yours.** You said go. The same six traffic situations on I-79 sections, each with the display awake and asleep:
  steady following, a hard-braking lead, a lead that brakes to a stop, uphill stop-and-go, pass and return, and a lane change the car
  has to abandon. Sixteen drives — the two lane-change trials with the display awake were driven three times each and all three had to
  pass, because that is where the first round missed on a single drive. The criteria were committed before the first drive and every
  drive was the first and only attempt. On all sixteen: no contact, no emergency stop, no warning from the measurement checks, every
  scored layer 99 or better. Sideways acceleration on the return lane change read 0.74–0.84 m/s² against the caution line of 0.98; the
  abandoned lane change turned back 0.10–0.14 m past where it planned to, against 0.20 m allowed; the closest approach to a lead was
  3.1 s of time-to-collision against a 2.0 s minimum. Three things you should know. First, these sixteen lane changes would have
  passed on the old measurement as well — this round shows the car passes; it does not by itself prove that yesterday's correction is
  what saved the first round, which stays "not met" on record (the proof that the old measurement was wrong is the separate check on
  205 recorded lane changes). Second, six of my thirteen forecasts were off — ranges drawn too narrow, one of them because I used two
  earlier readings when six were on file; no reading came near a line. Third, "passed" rests on five choices I made and you have not
  confirmed: what keeps the car behind its lead instead of passing, the caution line for the return, that the car waits behind a very
  slow lead rather than pass it, how many drives each trial got, and scoring on the corrected measurement. With the display awake the
  return still reads a little higher than asleep (0.02–0.05), about the size of the drive-to-drive spread — not explained, not near a
  line. Not tested: the unattended night run, more than three drives of any trial, a full stop on the climb, a slow lead beside a free
  passing lane, lane changes on tight curves, dense or oncoming traffic, lane reading on the multi-lane road (report-only — that is
  O5). Nothing about the car changed for this round.
- 2026-12-01 20:08 — O0, the standing nightly caution on the catch-up scenario "H8": **fixed at the measurement, on my reading of your "Go" —
  please confirm.** The score penalised H8 for taking 39.6 s to settle behind its lead, but H8 starts at rest 185 m back and no car could
  do it in under about 26 s. The score now counts only the time beyond what a perfect car would need from the same start. I replayed the
  change over every following-a-car recording on disk (252) and the 16 corridor gate drives: 15 readings went up (H8 and the two
  corridor passing trials, which all start far behind), none went down, and the one scenario that really is slow to settle (A2) keeps
  its small penalty. The next nightly should show H8 passing — that is the ruler changing, not the car. Not tested: no new drive, no
  nightly on it yet, display awake not sampled for H8. Not done: the long-run score history was not re-based onto the new scorer, so its
  next rows start a fresh comparison period.
- 2026-12-01 23:03 — O2, the two open traffic items, measured on the test benches only (no drive, nothing in the car changed): **(1)** a car
  following another car into a sharp curve arrives about 8 % faster than its own curve limit (the free car arrives at the limit) because,
  while it follows, the car-following law owns the braking and it eases off as the speed nears its target — on today's roads no curve is
  sharp enough behind a lead for this to show, so it is a gap in coverage, and the fix (let the curve limit do its own braking even behind
  a lead) is yours to schedule; **(2)** the lane-change timing guard behind a stop-and-go lead: of 55 bench cases, today's rule lets through
  exactly the four cases that end up late and refuses the three that would have made it — because a car launched behind such a lead only
  gets fast enough to commit once the lead has already begun braking. A guard that reads the lead's speed and braking, plus an in-flight
  abort while one is still possible, is my recommendation; both are your call. The reproducer I listed as a next step already existed
  since 11-26 — that step was stale. The long-run score history is now re-based onto the new scorer (530 recordings).
- 2026-12-02 00:31 — O2: built the fix for the lane-change timing guard behind a car that brakes, switched OFF by default. The planner now predicts
  how long a lane change will take by simulating itself following the car ahead — including that car's braking — instead of assuming its own
  speed holds. On the test bench: no late change in 19 commits (the old rule: 9 late of 21), and the car passes the stop-and-go lead a second
  earlier, while the lead is still fast. Not driven in Unity yet: the A/B on both display modes is written up and runs after tonight's automated
  window (02:00–05:30). One thing to expect: the bench car reaches the lane 0.5–1.1 s sooner than the Unity car, so the first round may read a
  near miss with the display awake, in which case the safety margin is re-measured from those drives and the round repeated. With a larger
  margin the car would not pass a 0–8 m/s stop-and-go lead at all — which is your "wait behind a slow lead" by another route. The old rule
  stays the default until the A/B passes.
- 2026-12-02 01:07 — O2: the lane-change timing guard's Unity A/B, round 1, met every criterion I wrote down beforehand — promoted: the new rule is the default.
  With the new rule the car never changed lanes behind the stop-and-go lead in four drives on both display modes — it followed, cleanly — because
  on the real car the moment a change would fit lasts under a second each cycle, less than the planner's one-second confirmation. With today's
  rule the car committed as the lead began braking in all four drives and straddled the lanes for 6.6–7.1 s (scored failed). Passing and
  aborting on the corridor (C1, C4) and on the three-lane highway were unchanged and clean. I had predicted the new rule would commit and
  narrowly miss; it did not commit at all — the safer error. What this does not settle: whether you WANT the car to pass a lead that cycles
  0–8 m/s (it now waits), and the margin behind a braking lead has no real-car sample because no such commit happened.
- 2026-12-02 23:40 — your "All": **O2 is MET and O5 is active.** The lane-change guard's new behaviour (follow a stop-and-go lead; pass a steady lead
  only from about 7.3 m/s) is accepted and stays the default; the free-lane stop-and-go scenario becomes C7 in the nightly as a following
  test; the lane-change reserve stays at 0.50; the curve-cap-behind-a-lead fix is filed under the later speed outcome; the in-flight abort is
  deferred; the lessons from 11-30 are in memory; behaviour changes keep the build-dark → A/B → promote model. Last night's automation ran
  on the new default for the first time and was clean (lateral 6 / 6, ACC 25 pass / 2 standing warnings; H8's warning gone at the ruler as
  predicted; C1 fresh on the new guard, 2 clean passes). O5 opens with one diagnostic drive — read the segmentation mask on the three-lane
  road — not with a 3-hour collection run.
- 2026-12-02 23:45 — O5, first step: I drove the three-lane road once with the perception model's raw mask recorded. The model DOES see both lines of
  the car's own lane on every frame — it just labels them both as the "centre line" class — and the code that turns the mask into lane lines
  expects only one such line, so it draws one line through the middle of the two and invents the other 7 m away. That is a decoding bug, fixable
  in code and testable on the recorded masks without a new drive. No retraining is needed for the three-lane problem; retraining stays on the
  table only for curves and rolling terrain, so the two decisions I listed for you (scenery timing, O4 roads in the set) are not yet due.
- 2026-12-03 21:10 — O5, a correction of last night's reading: the model does NOT label both lines of the car's lane as "centre line" — that was an edge
  artefact I misread. What really happens: the model sees the right line well and the left dashed line only in patches; the decoder hands over
  one line; and the code that completes a single line into a lane uses a wrong depth for the image row it reads (20 m instead of about 6 m) and a
  7 m default width — so a real line 1.8 m to the right is read as 6.6 m and the "lane" becomes 7 m wide. Reproduced offline exactly. I built a
  decoder that keeps the two nearest lines regardless of label (both lines found on 50 of 58 frames, within 4 cm of the truth), switched off by
  default until it is A/B'd; the single-line completion is the second fix. No retrain needed for this.
- 2026-12-03 21:24 — O5: the three-lane perception fix is built, switched off by default, and measured offline on six recordings: with the new decoder and
  the corrected single-line completion, the perceived lane on three-lane roads is within 1 cm (centre) and 7 cm (width) of the truth where today
  it is 3.1 m and 3.4 m off; on the single-lane tracks nothing changes to the centimetre. No retrain was needed. The Unity A/B (two roads with
  lane changes, two single-lane tracks, both display modes) is written down and runs tonight; promotion follows if it meets the bars.
- 2026-12-03 21:55 — O5: the three-lane perception fix was A/B'd on Unity, both display modes, and did NOT meet the bars I set beforehand — so it is not
  promoted. The perception itself is right: on the three-lane road the perceived lane is now within a centimetre or two of the truth where it was 3 m
  off, and nothing changed on the single-lane tracks. What held the score at 92 instead of 95 is the scorer: it counts how many lines the detector
  found, not whether the lane is right — it docks points for frames where one line was found and the lane correctly completed, and it gave 97 to the
  old perception on a stretch where it reported the wrong lane entirely. Changing that ruler moves the perception score on every track, so it is
  yours to decide; my recommendation is to change it, because it is the ruler your O5 goal ("no report-only exemption") is defined on.

- 2026-12-05 00:14 — User asked Codex to continue after the scoring handoff. The corrected ruler measures delivered lanes plus absolute accuracy in each between-manoeuvre stretch (worst stretch counts). Initial replay: 589 readable recordings, six goldens unchanged, every other layer unchanged; one old corrupt file explicitly excluded. No baseline re-freeze. Fresh decoder A/B round 2 criteria recorded before the runs; decoder defaults still legacy. O5 remains ACTIVE.
- 2026-12-05 01:03 — Round 3 passed 16/16 fresh cells on the corrected ruler with the arm proved in each snapshot. Decoder/completion defaults promoted, with full and individual rollback overlays. Hairpin/hill awake mask diagnostics Perception 100; existing speed/map warnings confirmed on goldens. Suite 6383 passed, final focused 139 passed; six baselines unchanged. O5 remains ACTIVE for the remaining traffic/abort cases and both-regime coverage; no commit/push requested.

- 2026-12-05 14:47 — O5: 39/39 awake registered cases and five full sections pass; 25 asleep cells remain under the user's awake-only constraint. First separate candidate trained, stopped at its preregistered cap and missed the offline target; active April weights unchanged. Dataset/loaded-weight proofs, failed attempts, previews and next validation-only diagnosis preserved in the reports.

- 2026-12-05 17:57 — O5 round8 OFFLINE READY after data-family coverage correction; selected0f248...; five awake A/B pairs underway. Earlier misses retained; April/defaults unchanged.

- 2026-12-05 18:14 — O5 precision round 8: OFFLINE READY; not promoted. Fresh final test: April→candidate paint IoU 48.09%→92.02%, left-edge recall 0.10%→92.03%; worst drive IoU 90.47%, worst left recall 83.06%. Awake A/B comparison PASS: 10/10 attempted drives; warnings retained. Prior misses retained; no bars moved, no promotion.

- 2026-12-05 22:45 — O5 registered39×2 criteria met; refined0f248... promoted after offline, paired both-regime, full matrix, compatibility/suite and default-load checks. Original H7 external-wake invalid attempt and all warnings retained. O4 is next; no speed/scenery/sensor-only expansion.
