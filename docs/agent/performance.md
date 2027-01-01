# AV Stack — Performance Brief

**January 1, 2027 · [Standalone camera memory](../plans/standalone-camera-memory-2027-01-01.md).**
Two reversed pairs measured 798.31 MiB combined median on average with the
front view and 808.65 MiB with three staggered additional views. Peak with
four views was 820.10 MiB. Normal pressure and no extra swap-outs during all
four launches. Hold exact image agreement and integrated driving checks.

**January 1, 2027 · [Startup and memory](../plans/surround-readiness-2027-01-01.md).**
The first captured front result arrived in 17.37 ms after three calibration
calls in the pooled-buffer trial. Staggered producer and front-result p99
were 3.06 and 18.96 ms. All 4,752 images arrived within 100 ms in each of
two runs. The pooled capture process peaked at 2,380 MiB. Separate import
still peaked at 3,260 MiB and host pressure reached warning during capture.
Stage 2 remains on hold.

**December 31, 2026 · [Bounded camera worker and measured front results](../plans/surround-worker-2026-12-31.md).**
Matched four-camera C# replay reduced worst-repeat active producer p99
from 2.59 to 0.44 ms. Private Unity with the small staggered triple measured
2.86 ms producer and 18.04 ms render-to-fit p99. Two warmup frames exceeded
the 100 ms diagnostic and the host swapped about 1.08 GiB. Keep Stage 2 on
hold until startup, memory and integrated shadow evidence are resolved.

**December 31, 2026 · [Surround camera budget](../plans/surround-compute-budget-2026-12-31.md).**
Across 11,520 static editor ticks, staggering three 320 × 240 views at 10 Hz
each gave a worst-repeat p99 of 7.69 ms through readback versus 9.17 ms
concurrent. With synchronous texture upload and JPEG, both missed the 8.33 ms
reserve target, as did the front baseline. Stage 2 stays on hold. Protect the
existing 200 ms feedback deadline and measure the whole pipeline separately.

**December 31, 2026 · Exit recorder contention.** In 2,429 complete 30-row batches across nine C35 drives, recorded perception time exceeded 20 ms in 510 of 14,574 rows at zero-based offsets 7–12, versus 166 of 58,247 measured rows outside those offsets. Both C36 drives together showed 66 of 2,406 versus 17 of 9,614. The 180.59 ms spike occurred at offset 7. Six earlier runs with independent HDF5 writing showed 20 of 5,784 versus 76 of 23,107. This is an association across different drives. It does not identify the exact blocking call in C36. C37 registers process isolation and records peak worker queue, prediction, controller wait and fit times on the host clock. The 20 ms analysis cutoff is descriptive only. Keep the original 200 ms command deadline.

**Last updated:** 2026-12-27 — console-property snapshot candidate. Previous: 2026-12-27 — display-on runtime candidate.

**Current console-property candidate (2026-12-27):** The user-authorized Jump-present stationary preflight remains NOT_MET at31.58584Hz, with sampled native support/fresh camera PASS and an actual60Hz display. The new host monitor's whole-Root copy costs7.8245ms median. An isolated candidate now reads only the two console properties twice, rejects mixed snapshots and preserves all typed lock/login/freshness/authority rules.315native checks pass, including19fault/parity cases; a component probe reduces8.9805ms whole-Root mean to0.2962ms for complete Capture. Full Mac/CI, new private player, actual connected pacing and fresh driving remain pending. No guard removal or B05 credit. [Evidence](../../data/reports/o4_console_property_snapshot_2026_12_27/README.md).


**Native clock diagnosis (2026-12-23):** Same-build stationary tests on the unlocked physical mini monitor reproduce56.3956Hz in software mode and59.9999Hz with display synchronization; actual native settings corroborate both after camera quality resets. Fresh284native checks, immutable210inputs, unchanged50Hz physics/13mps operating probe and new189-file private player/distinct backup pass. Launcher/acquisition now selects display for awake and software for asleep, preserving ordinary defaults and all existing gates. All158affected Python checks pass; full current-source Mac/CI and eight fresh targeted drives (including keep/no-request controls) remain pending. This is a demonstrated clock correction, not physical traffic-exit/model qualification. Allfailed sources and original350sNOT_MET retained; independent48/B05 remain open. [Evidence](../../data/reports/o4_native_display_clock_2026_12_23/README.md).

**Awake capture stopped for pacing (2026-12-23):** Frozen d462aad2 passes full Mac9863/timing4/goldens83/native275 reuse and all-step exact-tree CI372. Its quiet full350s awake recovery acquires validly but is NOT_MET solely at56.4689 render Hz versus the unchanged58.6 awake minimum. Physical recovery/source/mechanism/prediction pass,46974 future comparisons/0 violations,99.9393% moving native camera availability. Other3 checks are unrun; originals/STOP retained. The Mac later reports locked despite display-on; timing cause during the recording remains unproven. New acquisition-only candidate monitors console evidence throughout each awake drive and stops on lock/unavailability, retaining original observations. All116 affected checks pass. Full candidate checks/CI and unlocked stationary pacing preflight remain pending; no unchanged driving retry, new48 campaign or B05 completion is claimed. [Evidence](../../data/reports/o4_console_session_monitor_2026_12_23/README.md).


**C31 OFF native-startup audit (2026-12-20):** Frozen70e passes9596Mac/four timing plus existingXPASS/83goldens/native275/CI362 and three fresh awake positives (159,135future comparisons/zero violations). Its OFF drive physically passes99.9498998%camera/all5sigma100 but the source auditor expectsbase9on8actualpre-profilezero rows; originalNOT_MET and4asleepunrun remain. The audit now binds exact camera clock/observation text to already verified native initialization flags; absence, registry/capability/source/physical gates remain. All197affected checks pass, including32new native/receipt/provenance negatives; originalraw/grades unchanged. Actual source-only diagnostic passesall8019rows. FullanalysisMac/CI and explicit separately bound revalidation/resume remain pending. Runtime/model/native sources stay exactly70e; preserve validawakecaptures. Independent48/B05open. [Evidence](../../data/reports/o4_response_holdout_c31_2026_12_18/off-native-startup/README.md).

**C31 sensor-only active receipt work (2026-12-20):** Source746 passes9575Mac/four isolated timing plus existingXPASS/83goldens/native275/exact-sourceCI361. Its first fresh recovery retains source/physical/quality/mechanism PASS and46,881future comparisons/zero violations, but one real camera heading-allocation outage excludes two primary-recovery future points; original NOT_MET/sevenunrun remain. The candidate advances unchanged already-witnessed active timers from the real bound scalar/native receipts on explicitly sensor-only callbacks, avoiding another lateral snapshot. New/changed/releasing episodes retain full-camera processing; fresh qualified camera data still gates forecasts and admission. All312affected checks pass, including21new cases. Genuine-estimator paired component work falls4.574024to0.130522ms/receipt with exact three-hypothesis timer parity; whole-drive improvement is unproven. Full current Mac/CI/new8 remain pending; independent48 and B05 stay open. [Evidence](../../data/reports/o4_response_holdout_c31_2026_12_18/active-receipt-camera-work/README.md).

**C31 continuity lifecycle correction (2026-12-20):** The first continuity candidate5b7b2f13 passes9544Mac/4timing plus existing XPASS/83goldens, but five added startup/inactive/indication-change regressions fail before any capture. The producer now attempts passive continuation only for a witnessed active episode and unchanged accepted indication; other unavailable callbacks leave history untouched for the original fresh-camera rules. All405 affected checks pass; genuine gaps/contradictions/unobserved activations still fail. Original failure outputs/source are retained. Corrected full Mac/CI and eight new awake/asleep designs remain pending; native evidence requires exact reuse verification. Independent48 and B05 remain open. [Evidence](../../data/reports/o4_response_holdout_c31_2026_12_18/active-response-continuity/startup-lifecycle/README.md).

**C31 active response continuity (2026-12-19):** Source e5bcd050 passes Mac9492/timing4 plus existing XPASS/83goldens/native275/exact-source CI357. Fresh recovery passes47,134 future comparisons/zero violations; departure remains NOT_MET solely missing late forecast roles/phase4 despite physical/source/prediction PASS43,352/zero and99.817375%camera availability. One camera-unavailable row drops live response inputs and latches the original source-gap rejection; all original native data remains. A separately typed, non-authoritative scalar/native continuation now preserves only already witnessed active response timers, with all three hypotheses, unchanged accepted indication and original0.2s measured-source bound. It cannot supply lateral state, infer activation or produce forecast seeds until fresh qualified camera data returns. All400 affected contracts pass, including exact original timing, cancellation, source negatives and the actual stall pattern. Original failed raw/grades remain unchanged; full current Mac/CI and eight fresh awake/asleep designs are pending. Independent48/B05 remain open. [Evidence and limits](../../data/reports/o4_response_holdout_c31_2026_12_18/active-response-continuity/README.md).

**C31 camera-command delivery (2026-12-19):** Source df4 passes Mac9455/timing4 plus existing XPASS/83goldens, unchanged native275 and exact-head CI356. Fresh recovery and departure pass; coupled keep-lane remains NOT_MET solely at98.955159% native camera availability, with source/prediction/mechanism PASS and62,160 future comparisons/zero violations. Five cases are unrun. All raw/failures/frozen inputs remain preserved. The candidate batches original own/response history with the initial vehicle read, reuses that exact response once within its camera cycle and retains strict source checks, fallback and the late refresh. Bounded immutable clock-text parsing also preserves exact receipt values. All254 affected contracts pass; actual camera commands are identical with one fewer HTTP read, and pure history parsing improves90.10% in a source-equivalent component benchmark. Full current Mac/CI and new eight awake/asleep designs remain pending; unchanged native evidence requires exact inventory verification. Independent48 and full B05 remain open. [Evidence and limits](../../data/reports/o4_response_holdout_c31_2026_12_18/camera-command-delivery/README.md).

**C31 original native receive history (2026-12-19):** Source08b passes Mac9424/timing4/83goldens and CI355. Its first fresh recovery passes47,373 future comparisons/zero violations. The second departure remains NOT_MET: one0.279999901s native GET source gap exceeds the original0.2s limit, despite source/registered-return-absence/physical PASS. All25,072received GET packets were stored. Original native logs show regular updates (window maximum22.7ms) and bridge POSTs inside the hole; GET-only sampling omitted those intermediate received states. New opt-in v3 records complete original17-field states from the existing bounded bridge receive queue, without changing camera rows, driving inputs, native physics or gates. The client strips diagnostic history before returning data and binds each request to its capture epoch. All213 affected contracts pass, including the actual POST/ASGI/GET/client/writer/reader path, missing/future/conflicting/malformed sources and lifecycle/concurrency controls. Legacy v2 still rejects the original gap; original PASS/NOT_MET/raw remain unchanged. Native208inputs/275tests/private189files match. Full current Mac/CI and fresh v3 designs remain pending; independent48 and B05 remain open. [Evidence and limits](../../data/reports/o4_response_holdout_c31_2026_12_18/native-post-history/README.md).

**C31 recorded-physics duration (2026-12-19):** Prior8ce/CI349/Mac9284/timing4+existingXPASS/83goldens passes. Its first valid acquisition remains NOT_MET:349.759876s recorded physics span misses the unchanged350s/0.2s contract. Read-only diagnostics pass source/recovery/mechanism/physical checks and47214future comparisons with0violations; native moving camera availability is99.729486% and all24actors remain. Explicit capture duration now follows original recorded body epochs with latched invalid/rewound clocks and the existing bounded watchdog; wall defaults/gates/windows unchanged.90affected checks pass; current full Mac/CI/new eight designs pending. Exact unchanged native270/private build/probe is reused. Original failures/raw/sevenunrun preserved; full48independent and B05 remain open. [Evidence and limits](../../data/reports/o4_response_holdout_c31_2026_12_18/recorded-physics-duration/README.md).

**C31 canonical OFF physical report (2026-12-19):** Priorca62e24d Mac9277/timing4+existingXPASS/83goldens pass. A pre-capture audit reproduced seven OFF publication failures from optional raw-API NaN diagnostics. The collector now binds the original published physical JSON to its exact typed canonical API content and report hash; all physical/source failures and numerical/absence gates remain unchanged.103affected checks pass. All208native inputs and original270/private build/loaded probe remain identical and are reused. Current full Mac/CI and new eight350sawake/asleep designs remain pending; full48independent stays separate overnight and B05 remains open. [Evidence and limits](../../data/reports/o4_response_holdout_c31_2026_12_18/canonical-physical-report/README.md).

**C31 sampled-station source contract (2026-12-19):** The original7662ac8a Mac run passed9276checks but failed one unchanged source-pin test for the visible legacy sampled-station return. Restoring its named bestIdx form preserves the exact optimized nearest point and station.35affected and270fresh native checks pass; original native packet bytes and the test remain unchanged. Original full-suite failure/log/source are preserved. Fresh corrected full Mac/timing/goldens, changed-native build/probe, exact-head CI and eight350sawake/asleep designs remain pending. Full48independent stays separately frozen overnight; B05 remains open. [Evidence and limits](../../data/reports/o4_response_holdout_c31_2026_12_18/station-source-contract/README.md).

**C31 inactive native control history (2026-12-19):** Prospective source review confirms the no-request OFF path omitted all native indication history. The explicit native lock now records original receive/copy/physics identities and deadlines while keeping EverRequested false, no signal/transition and no maneuver authority. Default/positive behavior and strict absence/source gates are unchanged.270native and7strict Python/native interop checks pass. Superseded1c33370f full Mac work was intentionally stopped with original logs retained; its native build/CI are historical. Fresh current build/probe, full Mac/CI and all eight350s awake/asleep designs remain pending. No model/B05 qualification; full48independent remains separate overnight. [Evidence and limits](../../data/reports/o4_response_holdout_c31_2026_12_18/off-control-native-history/README.md).

**C31 measured native delivery repair (2026-12-19):** Prior reader2b865475 passes CI345,9269 Mac Python,4 isolated timing plus existing XPASS and83goldens. Separately declared24-actor diagnostics isolate full-road searches; an exact legacy-parity geometry index raises diagnostic render cadence51.695→59.194Hz. Final263native and96affected Python checks pass. The matched OFF control now installs an explicit native no-request lock while retaining the byte-identical positive world and all permission/absence gates; the original zero-actor attempt and shutdown-wrapper failure remain preserved. Changed-native build/probe, full current Mac/CI checks and all eight fresh350s awake/asleep designs are pending. Diagnostics earn no model/exit qualification; full48independent remains separate overnight and B05 stays open. [Evidence and limits](../../data/reports/o4_response_holdout_c31_2026_12_18/native-delivery-exact-search/README.md).

**C31 recorded producer reader and delivery diagnosis (2026-12-19):** Source2e91605 passes CI344,9243 Mac Python,4 isolated timing plus existing XPASS,83goldens and226 native checks; its new private build/loaded13mps probe is verified. The first valid350s awake acquisition remains NOT_MET because the collector used a filtered dashboard snapshot. The reader/routing correction passes232affected checks. Read-only analysis yields45,775correlated future comparisons/zero original-envelope violations, but physical grading exposes81.5330%moving camera-command availability and failed awake render cadence (36.85Hz). All failures/raw and seven unrun cases remain preserved. No model/B05 qualification; measured delivery diagnosis precedes further captures. [Evidence and limits](../../data/reports/o4_response_holdout_c31_2026_12_18/recorded-producer-reader/README.md).

**Traffic exit C23 targeted PASS:** Both dense exits, all14 safety/control drives and all4 matched blocked-lane comparisons pass awake/asleep. Fourteen fresh models pass (68,544 future observations/zero envelope violations); exact runtimeCI300 and required local7880Python/80native/timing/scoring checks PASS. Minimum driving camera availability99.565007%, all5sigma at least100.000000%. All33raw retained, including the unqualified two-car fixture; original extra visibility-coverage failures remain explicit. Full B05 remains open for genuine follower hazard, multi-lane/curved preparation and separate full qualification before B06. [Evidence](../../data/reports/o4_exit_body_lead_c23_2026_12_15/outcome/README.md).

**Anticipatory exit preparation:** C21 passes8freshmodels(37,416correlated observations/zero violations) and exactCI298, but its enabled fast-rear drive makes0commits/noexit despite99.8468%camera and all5sigma100%. Source371 sees the actual named future rear risk while speed preparation waits another1.26s for current-gap unsafety. C22 starts the existing lowering-only gap search earlier from current closing-rear projection, with every departure/recovery gate unchanged. All required local checks pass; fresh model/CI/enabled evidence is pending. All9raw/713artifacts retained;13enabled arms and full B05 remain open. [Evidence](../../data/reports/o4_exit_anticipated_gap_c22_2026_12_15/README.md); [plan](../plans/exit-anticipated-gap-c22-2026-12-15.md).

**C16 delivery fixes in validation:** Writer shutdown now drains before file close; per-image camera projection preparation preserves exact math; suppressed native commands retain cause identity without fresh authority. All 135 focused Python and 51 fresh Unity checks pass. 3,600 bit-exact projection cases and an 8.438% synthetic component improvement are diagnostic evidence only. Broader code checks, exact-head CI, six fresh model checks and enabled safety coverage remain pending. C15 NOT_MET and CI293 FAIL remain retained. B05 stays active before bounded driver reactions and B06. [Evidence](../../data/reports/o4_exit_camera_delivery_c16_2026_12_15/README.md); [plan](../plans/exit-camera-delivery-c16-2026-12-15.md).

**Radar forecast native outcome — NOT_MET:** Five of six fresh shadow checks pass. The asleep braking case physically exits but fails at 98.4146% camera-command availability, one command-provenance error and 181 future ego-envelope violations (37 speed, 144 station). All six supply 33,336 correlated scored future observations; five have zero violations. Expiry events cluster at 33.66–35.22 s alongside the speed dip; the complete delivery cause remains under investigation. Runtime CI293 also fails one recorder test: close can outlast its 5 s writer join and close the file during a write. The native drive has no logged close error, so these are separate investigations. All six raw drives, sidecars and frozen sources are retained and hash-verified. Enabled safety cases remain unrun; no unchanged qualification retry, numeric relaxation, B05 completion or promotion. [Evidence](../../data/reports/o4_exit_radar_forecast_2026_12_15/outcome/summary.json).

**Radar forecast correction in validation:** The next fast-rear case exposed an unsupported actor desired speed 15 m/s versus the qualified maximum 9. Its whole drive passes, but the causal addendum remains NOT_MET; 13 other baseline cells are unrun. A development-only analysis found 38 future ego errors. The private forecast now applies native radar candidate selection and visibility before feeding ACC; 91 affected checks pass. Fresh six-model actor 15 qualification and enabled safety checks remain pending; no broader B05 credit or promotion. [Evidence](../../data/reports/o4_exit_radar_forecast_2026_12_15/README.md); [active plan](../plans/exit-radar-forecast-2026-12-15.md).

**C12 fresh targeted outcome:** All six fresh model checks PASS (33,620 correlated future observations, zero envelope violations), and runtime CI291 PASS. All four 120 s, 24-actor matched traffic-exit arms PASS: enabled/off, awake/asleep. Both enabled drives deliberately slow from about 8.0 to 6.0 m/s, let the same initially blocking actor20 pass, then make one source-replayed lane change and physically exit. Current-gap confirmation is 3.20/3.28 s against the unchanged 1 s requirement; each departs on the first fresh passing full trajectory, before the old navigation window by 27.08/27.56 m. Original-source replay is 5.5 s; decision/reference/transport checks now pass for actual native committed events. Enabled camera availability is 99.2813%/99.6837% (original >=99% gate); all five empirical three-sigma metrics are 100%. Off controls pass with later commitments. All ten raw drives, sidecars and frozen sources are hash-verified and retained. C11/C10 and earlier failures remain unchanged. This closes the targeted traffic-exit prerequisite, with B05's other causal/control families, two unbound preparation families and separate full release still pending before B06. No default promotion or merge. [Evidence](../../data/reports/o4_exit_gap_confirmation_c12_2026_12_15/outcome/summary.json).


**C11 fresh outcome:** Six models PASS(33,489correlated observations,zero violations),runtimeCI289PASS. Enabled camera99.0518%passes99%,all5sigma100%,but zero commits/noexit; originalNOT_MET retained. The measured-gap/source preconditions hold for133consecutive assessments/10.06s, while full candidate passes fragment(max0.64s) and reset the shared confirmation flag.129blocked candidates retain original braking/time limits. The recording change has no committed native event to exercise. All7raw and3unrun comparisons preserved. Next isolate measured-gap preparation confirmation from the fresh complete departure gate without changing its1s bar or any safety/model bound. B05/fullrelease remain open beforeB06. [Evidence](../../data/reports/o4_exit_decision_target_c11_2026_12_15/outcome/summary.json).


**C11 local checkpoint:**46affected checks PASS(9new real-writer/recorder/analysis regressions),full7,773PythonPASS(16skip/8xfail),4isolated timing+existingXPASS,66scoring/comfort and5SSDguards PASS.189-file active/backup player and129native dependencies verified;49native source tests reused under equality,8MBHDFroundtripPASS. Actual command target and logical decision destination are separate without changing control math or gates; historical files and corruption failures are preserved. Commit/CI,fresh six-model qualification and enabled driving remain pending; B05/full release open beforeB06. [Evidence](../../data/reports/o4_exit_decision_target_c11_2026_12_15/README.md).


**C10 fresh outcome (2026-12-15):** Six models PASS(33,576correlated observations,zero violations) and runtimeCI287PASS. Enabled heavy-traffic drive physically exits and passes the original99%camera gate at99.5007%(17expirations),all five3sigma metrics100% and all layers99.68–100. StillNOT_MET on decision/reference/commit replay: the recorder conflates sent-command target1 with the post-send logical decision target2, producing a1→1event. The source-bound actual planner path and admitted1→2path are exactly equal; diagnostic event-only replay is5.45s, without changing the original failed verdict/raw. Preserve all7drives and3unrun comparisons. Next isolate logical-decision target recording/reading while retaining actual sent target and every gate. B05/full release remain open beforeB06. [Evidence](../../data/reports/o4_exit_command_stage_c10_2026_12_14/outcome/summary.json).


**C10 local checkpoint:**35staging checks PASS; full runtime Python7,763PASS(16skip/8xfail),4isolated timing+existingXPASS,66scoring/comfort and5SSDguards PASS. Independently copied189-file player/backup and129native dependencies verified,49native source tests reused under equality only;8MBHDF read-back PASS. Command order, private pre-control state, first-command/source/deadline/safety failures and actual camera hook are checked. Commit/CI, fresh six-model qualification and enabled driving remain pending; B05/full release stay open before B06. [Evidence](../../data/reports/o4_exit_command_stage_c10_2026_12_14/README.md).


**C9 fresh outcome:** All6models PASS(33,703correlated observations,zero violations), exact runtimeCI285PASS. Enabled awake physically exits with one source-replayed early commit,1.02s readiness and5.4s target time. StillNOT_MET:98.5586%native camera-command availability/63expirations; all5sigma100%,no physical boundary violation.27of29native misses overlap admission; calculation median31.99ms/p9541.70ms remains before camera publication. All7raw drives/3unruncomparisons preserved; no unchanged retry/promotion. Next isolate staged current-lane command publication with frozen pre-control owners and source/first-command proof. B05/fullrelease remain open beforeB06. [Evidence](../../data/reports/o4_exit_delivery_c9_2026_12_14/README.md).


**C9 local checkpoint:** Full7,729Python checks PASS(16skip/8xfail),4isolated timing+existingXPASS,283affected+existingxfail,37kernel/66scoringcomfort/5SSDguards PASS.189-file private player/backup and129Unity dependencies verified;49native tests reused under equality only. Full production-unit results match;1,621,164original-JSON actor-state component comparisons are bitwise equal, without native/full-rollout credit. Source/loader/binary-bound compiled predictor requires fresh6model checks and enabled driving; no candidate9native evidence yet. [Evidence](../../data/reports/o4_exit_delivery_c9_2026_12_14/README.md).

**Candidate9 delivery design:** C8 retains its physical exit and98.2447% camera-delivery failure. This isolated candidate leaves writer/epoch ownership unchanged and compiles the same scalar actor update and complete endpoint validation, with Python reference fallback, exact-parity tests and source/loader/binary qualification identity. Initial37kernel/283affected checks pass; full unit-fixture results match and median serial calculation is13.98%lower offline. This is not native evidence; full checks, fresh six-model qualification and enabled driving remain pending. All original gates/controllers/CNN/traffic remain unchanged. [Plan](../plans/exit-delivery-c9-2026-12-14.md).


**C8 fresh outcome (2026-12-14):** All6model trajectories PASS,33,411correlated future observations,zero envelope violations. Enabled awake physically exits with one early source-replayed commit,1.06s confirmation,5.4s target time and intentional slowing behind the same blocker. StillNOT_MET:98.2447% native camera-command availability below99%;77expirations,all5sigma100%,no body/boundary violation.29of34native misses overlap the admission span; recorded assessments median35.21ms. This correlation does not establish a sole cause. All7raw drives and3unruncomparisons retained; no unchanged retry/promotion. Offline82checksPASS and136-cell non-executable release draft prepared; multi-lane/curved preparation unbound. Next isolate source-bound delivery work, then fresh qualification and enabled positive before remaining B05families/full release/B06. [Evidence](../../data/reports/o4_exit_traffic_c8_2026_12_14/README.md).


**Candidate 8 implementation:** Actor validation keeps every original finite/type/nonnegative/identity/lane check while reducing dispatch; lane geometry is prepared within one assessment. Twenty SHA-bound saved inputs retain equal complete trajectories and assessments. Timing under a live remote-display workload is diagnostic only. The native scheduling probe ruled out the proposed child-completion delay, so its runtime change was removed. C7 native sensor-gap failure remains unresolved and preserved. Fresh model, enabled-exit and full qualification remain pending. [Plan](../plans/traffic-exit-c8-2026-12-13.md).

**C7 outcome:** The first fresh shadow drive is NOT_MET: camera availability97.2158%, independent moving coverage, physical completion and scoring fail. Unity logs a0.587s Update hitch and0.602s camera gap; physics77.0999727→77.4999725s exceeds the unchanged0.2s own-sensor limit. The observer correctly refuses moving reconstruction and the drive stops short. Retain raw SHA9643e2747ed8742b123213fad86748f9c18da86e1c9f95c2d0a2e20ce130f17f and all894expirations. Five model cells and all enabled arms remain unrun. Exact runtimeCI281PASS/full7659PASS does not establish native qualification. No unchanged retry, environment-only replacement credit, scalar-conversion causal claim, promotion or B05completion. Next isolated work targets remaining measured immutable-profile and constant-geometry computation; the native hitch remains a retained failure, with the strict observer behavior unchanged. [Evidence](../../data/reports/o4_exit_traffic_c7_2026_12_13/summary.json).

**C7 implementation checkpoint:**231affected checks PASS;20SHA-verified C6inputs match all original complete primary/recovery traces and assessments, including4passing snapshots. Exact numeric/geometry/validation overhead reduction lowers unloaded both-worker median47.5287to40.0628ms(15.7081%). Every original50ms point/full passing horizon and invalid-tail check remains; no measurement/source/forecast authority cache or numeric parameter/gate change. Native/model/driving/full release pending. Preserve C6physical exit/replayPASS and98.0143%camera failure. [Plan](../plans/traffic-exit-c7-2026-12-13.md).

**C6 fresh outcome:** All6model checks PASS(33,519correlated future observations,zero envelope violations). Enabled awake physically exits with one pre-window commit,1.08s confirmation and original-source replay5.45s; same blocker20 passesahead, no collision/boundary violation,all5sigma100%. StillNOT_MET98.0143%camera availability/57expirations; median passing calculation50.72ms. Exact runtimeCI279attempt2/full7619/timing/scoringPASS; cancelledattempt1basedonstale logsretained/corrected. Thread separation preserves results but does not solve delivery. Next isolated source reduces actual exact calculation overhead; all7raw drives/3unruncomparisons/fullrelease retained. B05active beforeB06. [Evidence](../../data/reports/o4_exit_traffic_c6_2026_12_13/summary.json).

**C6 implementation checkpoint:** Same-current-input primary and independent hold can run in the existing bounded workers, with strict epoch/hash/deadline/full-passing-horizon/check-set validation;165affected checks and22original-source replays pass(all3saved passing candidates exact). Native width replay uses exact float road-width/division arithmetic with one-ULP negatives. Offline wall time remains about49ms; actual delivery improvement is unproven. Fresh6model checks then enabled driving/full release remain pending. Preserve allC5failures and raw sources; no gate/default/controller/CNN/traffic changes. [Plan](../plans/traffic-exit-c6-2026-12-13.md).

**C5 fresh outcome:** All6model checks PASS (33,518correlated future observations,zero envelope violations); runtime716cd1b CI277/full7,595/timing/scoring PASS. Enabled awake physically exits with one pre-window commit after1.02s confirmation, no collision/boundary violation, all5empirical3sigma100%. Qualification NOT_MET:97.7261%camera availability/65expirations and replay lane-width representation mismatch. Exact native float road-width/division arithmetic explains the reader failure offline without tolerance; remaining computation latency needs correction. All7raw drives retained;3comparisons/full release pending. No unchanged retry/promotion; B05active before B06. [Evidence](../../data/reports/o4_exit_traffic_c5_2026_12_13/summary.json).

**Active traffic-exit C5:** Producer now rejects remaining-path observations before path.u0using the consumer's already-existing domain. Exact failed C4input remains unchanged/rejected; no tolerance/value correction/driving restriction. Idle recovery workers use public shutdown/join after work completes; outstanding work retains bounded owned-worker kill. All150affected checks PASS. C4three raw captures/failure remain preserved and excluded; new6model/native and enabled driving/full release remain pending. Parallel same-current-source assessment, CNN/controllers/traffic/confirmation and all thresholds unchanged. [Current plan](../plans/traffic-exit-c5-2026-12-13.md).

**C4fresh checkpoint:** First2awake model checks PASS; braking physically PASS but model NOT_MET on one continuation source6.73026e-11m before path start at the same epoch. Consumer interval validation correctly rejects it; producer omits the matching lower bound. All3attempts/raw/frozen sources retained; asleep3and enabled0unrun. Runtime cf8128d CI275/full7,590/timing/scoring checks pass separately. Next isolated fix aligns producer with its existing domain, without correcting source values, tolerance, gate relaxation or driving restriction. B05 remains active before B06. [Evidence](../../data/reports/o4_exit_traffic_c4_2026_12_13/summary.json).

**Active traffic-exit C4:** Bounded prewarmed independent-recovery process pool; exact input/token/native-frame/epoch/horizon binding, current feedback deadline, failure/stale/malformed/closure checks and same-source serial fallback. Original full diagnostic and passing prediction/recovery math remains. All145affected checks and30saved native-source replays pass; measured offline passing median46.86ms versus88.13ms serial. Fresh source model/driving/full release remain pending. Preserve C3's NOT_MET enabled drive and all earlier evidence. No model policy, scene, controllers, confirmation, thresholds or default change. [Current plan](../plans/traffic-exit-c4-2026-12-13.md).

**C3 fresh outcome:** All6model trajectories PASS (33,705correlated future observations,zero envelope violations); runtime db7d053 has green CI273 and full7,560local passes. Enabled awake120s remains NOT_MET:0commits/noexit,98.1191%camera availability,72expirations,100%all-five empirical3sigma.11complete candidates pass transiently. Same-input parallel recovery preserves all4saved passing snapshots while reducing median assessment88.96ms to47.05ms offline. Next isolated source: bounded current-job worker, exact epoch/input binding, fault/stale/deadline/shutdown checks, then fresh relevant qualification. Preserve all failures; B05 and full release remain active before B06. [Evidence](../../data/reports/o4_exit_traffic_c3_2026_12_13/summary.json).

**Active traffic-exit candidate3:** Stop live new-departure evaluation after an unchanged interval check has already failed; passing candidates retain complete predictions and independent recovery. Original-source replay27snapshots matches full diagnostic results, decisions and exact motion prefixes. Fresh model/native driving remains pending for this changed source. Preserve candidate2's six model passes and failed enabled drive separately. B05 stays active before B06; no gates, controllers, traffic fixture or defaults change. [Current plan](../plans/traffic-exit-c3-2026-12-13.md).

**Traffic-exit C2 checkpoint:** All six fresh model checks pass;34,107correlated future observations,zero envelope violations. Executable f7476a5 has green exact-head CI. Enabled awake traffic exit remains NOT_MET:0commits/noexit,96.6108% camera-command availability,110expirations; eight complete candidates pass transiently. Comparisons/threats/full release remain pending. Preserve all failed sources and raw SSD captures; no unchanged retry or promotion. Next isolated candidate investigates exact early rejection after an existing safety failure, with full passing-candidate/recovery assessment and unchanged gates. See the [C2 result](../plans/traffic-exit-c2-2026-12-13.md).

**Traffic-exit candidate 2 (2026-12-13):** Candidate1 at `4bfe190` passes three awake model checks but its first asleep holdout is NOT_MET: 11/12 required reacting actors (one supplied0.46s versus0.5s), and native branch heading repeats despite advancing station. Physical exit,99.8252% camera availability and all uncertainty coverage pass; the original failed qualification/source is retained without retry. Exact float32 replay reproduces native headings within0.000008 degrees. The native writer now evaluates the same interpolated displacement locally in double arithmetic, preserving the half-window and all lint/scoring bars; replay staircase falls15.38%→1.03%. A stronger prospective left-lane platoon keeps all24actors and the45m target gap. Native49/49 and related Python77 pass; full Python7546pass/20skip/8xfail and isolated4pass+existingXPASS. A new private player and exact distinct backup are built. Fresh six-cell qualification and enabled driving remain pending, with no promotion. See the [C2 plan](../plans/traffic-exit-c2-2026-12-13.md) and [report](../../data/reports/o4_exit_traffic_c2_2026_12_13/README.md).

**Traffic-exit correction candidate (2026-12-13):** The live velocity-profile constraint and private forecast used ego plus radar closing rate as lead speed, although the producer defines positive rate as closing. Both now reuse ACC’s existing ego-minus-rate lead estimate; the production-chain harness matches. Closing/receding/stopped/same-speed and predictor parity regressions pass. Live admission also skips an unused recovery calculation only after a blocked primary; a passing departure still requires recovery, and diagnostic callers keep both. All 179 affected checks pass. A saved-state blocked assessment drops from about 88 ms to 44–45 ms with identical primary results; this is offline timing only. The 28 historical/parity and 73 profile/scoring/comfort checks pass (overlapping groups); isolated timing has four passes plus one existing XPASS. Dated numeric reproductions retain their original producer explicitly, without changing assertions; current harness parity and stop-and-go driving use the corrected default. Full suite repetition, hosted CI and new source-bound six-cell model qualification/live driving remain pending. The prior qualified source and failed drive are preserved. No gates, gains, forecast step, CNN or defaults change. See the [active correction plan](../plans/traffic-exit-lead-speed-2026-12-13.md).

**Fresh source-history validation (2026-12-13):** SSD capture setup passes with pinned volume identity, complete-output reservation and a 15 GiB live floor on both volumes. All six fresh awake/asleep model checks pass on runtime source `0db732a`: 33,859 correlated future observations, zero registered envelope violations, unchanged policy/domain and 50 ms integration. The three asleep captures have no display wakes or remote interactions. This model result does not close B05. The fresh enabled 120 s heavy-traffic exit is **NOT_MET**, with zero commits and no exit. Moving camera-command availability improves from 86.6609% to 96.1601%, below the unchanged 99% requirement; all five empirical three-sigma coverage metrics reach 100%. All 77 complete candidates are blocked by predicted traffic braking and/or target-lane timing. Exact saved-source replay confirms a timely 5.2 s candidate still fails braking margin by 0.9103 m/s². Buffered native history is actually admitted (165 samples across 87 frames). The remaining comparison arms were not acquired after this positive failed. Preserve both failures and frozen sources; no unchanged native retry or runtime promotion. Next: a feasible coupled speed/path/gap candidate and source-bound assessment scheduling, then fresh relevant qualification and enabled positive before controls/full release. CNN weights, controllers, gates and default configuration are unchanged. See the [fresh evidence](../../data/reports/o4_exit_source_history_2026_12_13/summary.json), [source-history repair](../plans/exit-source-history-2026-12-12.md) and [next-step plan](../plans/exit-coordination-next-2026-12-13.md).

**First enabled coordination drive — NOT_MET (2026-12-12):** The frozen 120s awake yield-behind attempt acquired cleanly with all 1,239 source pins verified and the 15 GiB live disk reserve preserved, but recorded zero lane-change commits and no physical exit. Moving camera-command availability was 86.6609%, station three-sigma coverage 88.7263%, and 1,501 camera-feedback expirations occurred. The complete report also retains traffic-density/body-bound and speed-score failures. Recorded localization begins rejecting innovations after repeated 75–110 ms synchronous admission assessments, followed by 1,478 localization-age-unavailable frames. Timing/source handoff is the next bottleneck to reproduce and fix; a complete causal fix is not yet established. The bounded motion model's prior independent qualification remains a separate result. All raw/sidecar/frozen sources and failures remain preserved; the other three comparison arms were not run, and unchanged native retry is forbidden. No gates, controller/model parameters or defaults changed. See the [design failure](../../data/reports/o4_exit_coordination_admission_2026_12_11/admission-c1/awake_enabled/diagnosis.json). This is the retained first failure; SSD setup and a second enabled attempt are reported above. Full release qualification remains pending; on-ramp execution stays next after B05.

**Decision diagnostics — first implementation slice complete:** Four selected fresh captures pass in awake/asleep regimes: two yield exits, no request and blocked refusal. All recorded diagnostics match actual decisions, with no observer errors. The current-gap/navigation overlap is 11.46–11.50 seconds, including necessary speed matching; complete future speed/path readiness remains unknown. The observer cannot authorize motion, advance timers or add vetoes. Injected-failure writer commands and twin planner state remain identical. Validation: 7,361 Python tests passed, 16 skipped and 8 expected failures; four isolated timing tests passed plus one existing unexpected pass; 28 new tests and 122 affected checks passed. Native sources, model, controllers, gains, speed rules and scoring limits are unchanged. See the [report](../../data/reports/o4_exit_decision_diagnostics_2026_12_10.json), [timeline](../../data/reports/o4_decision_diagnostics_evidence_20261210/decision-timeline.html) and [slice plan](../plans/exit-decision-diagnostics-2026-12-10.md).

**Coupled speed/path assessment — offline checks PASS:** One explicit production matching ramp now drives reference timing, whole-interval body clearance, IDM braking demand, road/deadline and lateral acceleration. Body rotation and the speed-change term are included. The existing in-lane ruler/bar remains separate from full-body containment; no driving gate is added. All 82 selected historical frame assessments are explicitly conditional. The first passing current gap still needs about 5.65 seconds on the proposed ramp, exceeding the unchanged 5.5-second bar; later selected references pass at about 5.40 seconds while navigation remains approach. Actual speed is 0.26–0.29 m/s below the reference at those samples, so earlier driving feasibility and avoidable delay remain unqualified. Validation: 38 new tests, 163 targeted checks and 7,399 full Python tests pass; 16 skipped, eight expected failures. Four isolated timing tests pass plus one existing unexpected pass. No fresh native captures were taken for this offline-only slice. See the [report](../../data/reports/o4_coupled_exit_assessment_2026_12_10.json) and [slice plan](../plans/coupled-exit-assessment-2026-12-10.md).

**Active milestone — exit coordination before on-ramps:** The user authorized completion of B04/B05 before active on-ramp work. Use the [bounded contract](../plans/exit-coordination-2026-12-10.md) for actual ego response, evolving supported traffic, uncertainty/recovery, passive integration, coordinated admission and fresh driving/release evidence. The [behavior/capability roadmap](capability_roadmap.md) is the maintained taxonomy and dependency index. Offline reference/diagnostic results do not close this driving milestone. Avoid adding unrelated capability scope.

**Two added traffic levels — targeted PASS:** Moderate12/heavy24 reactive cars pass all12registered awake/asleep exit, blocked-refusal, mainline and light-control checks. Positive fixtures explicitly provide130m/140m insertion slots; blocked target spacing remains25m. Native moving camera-command availability is at least99.6852%, empirical3sigma coverage100%, minimum layer98.8911 and maximum lateral estimate error0.02950m. The four positive exits also show exit-lane followers braking in response while the ego body enters their lane. Full Python7,302passed/16skipped/8xfail; isolated timing4passed+existingXPASS. Native source/dependencies129unchanged, with prior44source-level tests reused and a separately pinned private rebuilt player exercised by fresh drives. Report: `data/reports/o4_exit_traffic_levels_2026_12_09.json`.

**Scope and next gate:** Complete actor recording now retains12/24cars instead of silently truncating at four. A reproduced shared writer defect is fixed: a station correction just behind an accepted lane-change origin retains the origin and matched abort derivatives instead of jumping to the target lane. This changes a shared reference writer, so the earlier108-case qualification applies to its historical tested version; a separate frozen original-road campaign is pending before releasing this branch. Model, controller gains, speed limits, normal default configuration and all source/uncertainty/comfort/scoring limits are unchanged. Traffic is fixed-lane IDM with explicit simulator rear/side assistance; no tight-gap, cut-in, real-road or on-ramp execution qualification follows. Earlier sparse-paint means60%versus75%mainline dash support with unchanged brightness/solid ramp edges; it does not establish faded/missing-paint capability.

**Historical O4 physical exits — qualified on9fa283c:** All16physical exit cases pass across awake/asleep displays, including traffic, blocked/late refusal, curved/sparse-paint branches and post-commit accelerating-follower abort. All10feature-on matched candidates,78original highway cells and4default/rollback probes pass (108required cells). All10feature-off fork comparators fail and remain reported; the first final round's98.9899% native-delivery miss is also preserved. Required-cell minimum native camera-command availability99.0819%, minimum layer95.8776; exit empirical3sigma minimum100.0000%, maximum lateral-estimation error0.03161m. Published108byte-identical qualifying recordings. The frozen CNN, controller gains, speeds, source/uncertainty/freshness/comfort/scoring limits and normal mainline default remain unchanged. Exit execution is explicit opt-in. Root rear/side traffic still uses declared simulator assistance; branch rear/side remains unknown, with no new branch lane-change or merge authority. Full7,273Python/four isolated timing/44native tests pass; tested code9fa283c has exact-head CI success. Exact-final-head CI is verified separately in the publication receipt. Report: `data/reports/o4_exit_execution_qualification_2026_12_08.json`. The next feature remains on-ramp merging; the current traffic branch has the separate release gate above.

**O4 moving-junction perception — 2026-12-08 00:35 EST:** Continuous joint station/lateral/body-heading estimation and full covariance are validated in shadow on two fresh native drives (awake/asleep), with four causal main/alternate-chart replays. Minimum moving availability and uncertainty eligibility 99.5106%; all station/lateral/body/course empirical three-sigma coverage 100%; maximum lateral error 0.02126 m. Four coordinate changes preserve world pose, covariance and original image identity; overlapping paint IDs remain unresolved where appropriate. Localization is explicitly ideal simulator GNSS/map assistance, exposing scalar analytic station only. Frozen CNN, normal mainline camera-feedback default, controllers, speeds and gates are unchanged. Conservative matching acceleration preserves exact hypotheses and full estimator sequences. This is offline moving-shadow evidence, without live command-delivery or physical exit completion credit. Next: shared physical branch path/collider and all-writer integration, then the seven registered exits plus original 39×2 matrix before promotion; merges follow exits. Contract: `docs/plans/o4-moving-junction-perception-2026-12-07.md`; report: `data/reports/o4_moving_junction_perception_2026-12-07.json`.

**Camera-led lane feedback released — 2026-12-07 08:04 EST:** `camera_lane_map_context` is the normal lateral-feedback default. All 39 registered cases in each display regime pass (78 unique cells), five matched baseline/camera pairs per regime pass, and both normal-default loading probes pass. Minimum actual moving camera-command availability 99.1786%; minimum layer 96.0037; minimum empirical position/body/course three-sigma coverage 100.0000%; maximum lane-position estimation error 0.05526 m. Measured maneuver tracking overhead is at most 0.1950, within the unchanged 0.50 reserve. The frozen refined CNN, speeds, controller laws/gains, scoring bars and 200 ms native freshness deadline are unchanged. Maps still provide route geometry and assisted GNSS/map-station localization; own sensors are simulated, and rear traffic remains `gt_lane_table`. Raw truth stays separate for grading/protection; unavailable camera state requests a stop and never a truth-steering fallback. Eighty byte-identical qualified recordings are published; failed and interrupted attempts remain uncredited. Rollback: `config/exp_ab_lane_reference_lane_model.yaml`. See `docs/plans/perception-lane-feedback-integration-report-2026-12-06.md` and `data/reports/perception_lane_feedback_release_2026-12-06.json`. O4 topology/route intent, then exits and merges, is next; implementation plan: `docs/plans/o4-exits-onramps-master-plan-2026-12-06.md`.

## Moving-junction offline compute

Four fresh exact-source main/alternate-chart replays: worst total estimator/localization p95 79.06 ms; maximum single call 102.06 ms. This excludes CNN inference, HTTP transport, Unity delivery and native first-command age, and supplies no live deadline qualification. The paired development matcher p95 fell from 197.98 ms to 24.79 ms with exact accepted-hypothesis/decision parity on 658 frames. Conservative interval rejection and frame-local prediction caches preserve full state/covariance/identity/epoch sequences on all four retained pre-optimization replays. Search stopped after two candidates; no thresholds/noise/gains changed. Source-bound evidence is in the canonical moving-junction report.

## Historical 2026-08 performance brief

**Status at that time:** Findings 1 and 2 investigated and CLOSED (neither was a bug).
Blocked on Finding 4a (Unity licence). Unity does 60 FPS interactively.
**Source recording:** `data/recordings/recording_20260506_042045.h5` (720 frames,
`highway_h9_adjacent_lane_parallel_reject`, 2026-05-06 — the most recent fresh
Unity run at time of writing).

---

## Headline (revised 2026-08-12 after live A/B)

**Unity is not slow on this Mac Mini. It renders at 60 FPS interactively.**
The 6.7 FPS figure below came from a recording made under **launchd at 4 AM**,
and is a property of that execution context — not of the hardware.

Two live 60 s runs on `tracks/s_loop.yml`, taken interactively on 2026-08-12:

| | May 6 (ACC, under launchd) | Aug 12 (s_loop, interactive) |
|---|---|---|
| Loop rate | 6.23 Hz | **21.8 Hz** |
| Loop period p50 | 145.8 ms | **51.7 ms** |
| `unity_render_frame_dt_ms` | 150.0 ms (6.7 FPS) | **16.67 ms (60 FPS, vsync)** |
| Pipeline p50 | 69.2 ms | 16.9 ms |
| Perception p50 | 49.6 ms | 14.3 ms |
| Severe frames (>200 ms) | 26.0% | **0.00%** |
| `sync_packet_fallback_active` | 100% | **0%** |

16.67 ms is exactly vsync. `sync_packet_skipped_unity_frames` p50 = 3 confirms
the loop consumes roughly every third Unity frame, i.e. it is not starved.

**The premise behind the acc-sweep pre-flight cadence gate (`8e95382`) — "Unity
cannot sustain 30 FPS on this machine" — is false interactively.** Whatever
degrades Unity under launchd (most likely lack of a window-server / GPU session
for a headless-ish 4 AM context) is the thing to fix, and it is an environment
problem, not a hardware or code problem.

Fresh `s_loop` scored **99.0 / 100** (Trajectory 96.3, PASS) — matching the
frozen 99.0 / 96.5 baseline almost exactly. The 91 nights of frozen scores were
*accurate*, just stale.

---

## How to reproduce this measurement

The project already ships the attribution tool. Do not write a one-off script.

```bash
python3 tools/analyze/cadence_breakdown.py <recording.h5>
python3 tools/analyze/cadence_breakdown.py --latest
python3 tools/analyze/cadence_breakdown.py <rec.h5> --output-json out.json
```

Per-stage timings are recorded in HDF5 under `control/`:
`perf_wait_input_ms`, `perf_perception_ms`, `perf_planning_ms`,
`perf_control_ms`, `perf_hdf5_write_ms`, `e2e_latency_ms`, `mpc_solve_time_ms`.

---

## Measured baseline (2026-05-06 recording, 720 frames)

| Stage | p50 | p95 | Share of loop |
|---|---|---|---|
| **Wall loop period** | **145.8 ms** | 237.4 ms | → 6.23 Hz |
| `perf_wait_input_ms` | 74.6 ms | 154.4 ms | 51% (idle) |
| `pipeline_ms` | 69.2 ms | 87.1 ms | 47% |
| ├─ `perf_perception_ms` | **49.6 ms** | 62.4 ms | **72% of pipeline** |
| ├─ `perf_planning_ms` | 6.6 ms | 9.3 ms | 10% of pipeline |
| ├─ `perf_control_ms` | 1.6 ms | 4.3 ms | 2% of pipeline |
| └─ `perf_hdf5_write_ms` | 0.01 ms | 0.03 ms | ~0% |
| **`unity_render_frame_dt_ms`** | **150.0 ms** | 172.0 ms | **the ceiling** |

Severe frames (>200 ms): 26.0% (187/719).

Tool's own verdicts on this recording:

- `[alert] QUEUE_BACKLOG` — front queue depth p95 = 48.0 at max 48.0
  — **FALSE POSITIVE**, see Finding 1
- `[alert] PACKET_FALLBACK` — sync packet fallback active on 100.00% of frames
  — **FALSE POSITIVE** (configured `packet_shadow` mode), see Finding 1
- `[warn] FRAME_SKIPS` — `stream_front_frame_id_delta` mean 1.071, p95 2.00
- `[warn] WAIT_INPUT_DOMINATES` — on severe frames, wait exceeds pipeline
  — **real**, and consistent with the Unity-bound headline

Treat the two alerts as tool bugs until T-PERF-METRIC-2 lands.

---

## Finding 1 — Camera transport is HEALTHY; two diagnostics are false positives

**Investigated 2026-08-12 and closed. Do not re-open without new evidence.**

An initial read of `cadence_breakdown.py` output suggested the camera FIFO was
saturated and serving ~9-second-stale frames (`stream_front_queue_depth` pinned
at 48/48, `stream_front_unity_dt_ms` p50 = 9,352 ms). **Both signals are
misleading. Actual frame age is fine.**

### The real number

`vehicle/stream_front_latest_age_ms` — **p50 = 39.5 ms, p95 = 95.4 ms, max =
151.3 ms.** Consumed frames are well under one Unity render period old. Control
is not eating stale frames.

### Why `stream_front_unity_dt_ms` is not frame age

`av_stack/orchestrator.py:10432` computes it as:

```python
stream_front_unity_dt_ms = float(timestamp - float(unity_time_value)) * 1000.0
```

That subtracts **Unity's simulation clock** (`unityTime`) from a
**different clock** (`timestamp`). It measures epoch offset plus relative drift,
not staleness. Evidence from `recording_20260506_042045.h5` (720 frames):

| Check | Result | Meaning |
|---|---|---|
| Value on frame 0 | **7,785 ms** | A backlog cannot be 7.8 s deep at frame 0 |
| corr(value, frame index) | **+0.946** | Tracks elapsed time, not queue state |
| Drift first → last | +2,691 ms over ~115 s | ≈2.3% clock drift between the two |
| corr(value, queue depth) | n/a — depth std = 0 | No relationship to the queue at all |

This is a textbook `feedback_diagnostic_labels_can_be_buggy` case: the metric
name implies frame age, the implementation is a cross-clock subtraction.

### Why queue depth 48/48 is by design

`bridge/server.py:3284` sets `queue_depth = len(queue_obj)` on a
`deque(maxlen=48)`. A full ring buffer is the *steady state* of a bounded deque:
appending past capacity evicts the oldest. Combined with a 39.5 ms consumed-frame
age, the reader is clearly taking the newest entry — i.e. the transport already
has latest-wins semantics. The queue holds 48 frames of recent history; it is
not a backlog the consumer must drain.

`cadence_breakdown.py`'s `[alert] QUEUE_BACKLOG` ("Consumer likely slower than
producer") fires on `depth ≈ capacity` and is therefore a **false positive** for
a ring buffer designed to sit full.

### Why 100% packet fallback is expected

`config/av_stack_config.yaml:1078` sets `sync_packet_mode: packet_shadow`, whose
own comment reads: *"Closed-loop remains on latest camera + latest vehicle.
Shadow packet path records continuity only."* The active FIFO packet path is
deliberately unused, so `sync_packet_fallback_active = 100%` is the configured
design, not a failure. `cadence_breakdown.py`'s `[alert] PACKET_FALLBACK`
("Control is relying on legacy/partial transport") describes intended behaviour
as a fault — also a **false positive**.

### Follow-up work this created

- **T-PERF-METRIC-1** — `stream_front_unity_dt_ms` should either be renamed to
  disclose that it is a clock-offset diagnostic, or recomputed against a
  same-domain timestamp. As written it will mislead every future reader.
  (Related: `feedback_field_naming_for_single_writer_provenance`.)
- **T-PERF-METRIC-2** — `tools/analyze/cadence_breakdown.py` should suppress
  `QUEUE_BACKLOG` when the queue is a bounded ring buffer (compare
  `latest_age_ms` against the render period instead of depth against capacity),
  and suppress `PACKET_FALLBACK` when `sync_packet_mode` is `packet_shadow`.

**Not** related to the `project_h5_harness_deferred` "bridge payload age 34 s"
symptom — that tripwire remains open and needs its own evidence.

---

## Finding 2 — GPU contention: TESTED AND REFUTED (2026-08-12)

**Do not pursue. Keep `use_gpu: true`.**

Controlled A/B, two 60 s runs back-to-back on `tracks/s_loop.yml`, identical
config except `perception.use_gpu`:

| Metric | Arm A (`use_gpu: true`, MPS) | Arm B (`use_gpu: false`, CPU) | Verdict |
|---|---|---|---|
| `unity_render_frame_dt_ms` p50 | 16.67 ms | **16.67 ms** | **No change — contention refuted** |
| `perf_perception_ms` p50 | **14.3 ms** | 29.9 ms | MPS is **2.1× faster** |
| Loop rate | 21.8 Hz | 22.9 Hz | Both vsync-bound; no meaningful diff |
| `perf_wait_input_ms` p50 | 34.6 ms | 3.8 ms | Slower pipeline just absorbs idle time |
| Severe frames | 0.00% | 0.00% | Both healthy |

Recordings: `recording_20260812_100323.h5` (A), `recording_20260812_100455.h5` (B).

Taking perception off the GPU did **not** speed Unity up by even a rounding
error — Unity is vsync-locked at 60 FPS in both arms and has headroom to spare.
Meanwhile MPS is unambiguously the better placement for perception. The original
hypothesis was reasonable (one unified-memory GPU, both consumers) but the data
says the GPU is simply not the contended resource here.

Config was restored to `use_gpu: true` after the test.

<details>
<summary>Original hypothesis (superseded — kept for the reasoning trail)</summary>

`config/av_stack_config.yaml` sets `use_gpu: true`, `prefer_mps: true`, and MPS
is available on this machine. `perception/device_utils.py::resolve_torch_device`
therefore places the segmentation model on the **same Apple GPU Unity renders
with**. Apple Silicon is a unified-memory SoC with a single MPS device — this is
direct contention, not a theoretical concern.

The active path is confirmed segmentation, not the CV fallback:
`perception/detection_method` = `segmentation` on 720/720 frames. (Note:
`CLAUDE.md` still describes the CV fallback as "de facto active" — stale for
ACC scenarios at minimum.)

49.6 ms p50 is slow for a 256×512 forward pass, consistent with contention plus
per-call MPS launch overhead. The code also builds the tensor on CPU
(`torch.from_numpy(resized.astype(np.float32) / 255.0)`) before transfer, adding
a sync point per frame.

**Cheap experiment (one run):** set `perception.use_gpu: false`, run one
scenario, and compare `unity_render_frame_dt_ms`. If Unity's 150 ms drops,
contention is confirmed and CPU-vs-GPU placement becomes a real scheduling
decision rather than an assumed win.

</details>

---

## Finding 4 — Two hard blockers stop ANY Unity run (found 2026-08-12)

Both were hit while trying to run the Finding 2 experiment. Together they mean
`start_av_stack.sh` could not launch the simulator at all, despite a
perfectly good player sitting on disk.

### 4a — Unity Editor license is not activated

```
[Licensing::Client] Error: Code 404 ... Found 0 entitlement groups and 0 free entitlements
[Licensing::Module] Error: 'com.unity.editor.headless' was not found.
No valid Unity Editor license found. Please activate your license.
```

`~/Library/Application Support/Unity/Unity_lic.ulf` does not exist and there is
no `licenses/` directory. Every `start_av_stack.sh` run attempts a player build
first, so **every run fails with exit 198**.

**Requires human action:** sign in to Unity Hub and reactivate the Editor
licence. Running an already-built player does not need a licence — only builds do.

### 4b — `--skip-if-clean` never skips (bug)

`build_unity_player.sh:97` compares source mtimes against:

```bash
build_time=$(stat -f "%m" "$BUILD_OUTPUT")   # mybuild.app — the DIRECTORY
```

A `.app` bundle's *directory* mtime only tracks its immediate entries. On this
machine the bundle dir read `2026-04-16` while its actual contents
(`Contents/MacOS/AVSimulation`, `Contents/Resources/Data/globalgamemanagers`)
were built `2026-05-06`. So `build_time < latest_source` always holds, the skip
never fires, and the escape hatch that would have dodged 4a was itself broken.

**Fix:** either `touch "$BUILD_OUTPUT"` at the end of a successful build, or
stat `Contents/MacOS/*` instead of the bundle directory. Filed as
**T-UNITY-SKIP-CLEAN**.

Workaround used on 2026-08-12: `touch unity/AVSimulation/mybuild.app`, after
which `--skip-unity-build-if-clean` correctly reported *"Unity player is up to
date"* and the run succeeded (exit 0).

**The built player is current** — it postdates both `04d5df8` (Unity 6 shader
crash fix) and `4acf393` (radar fix), so it is safe to run as-is until the
licence is restored.

---

## Finding 3 — Small, safe wins (will NOT move FPS)

Listed because they are free, not because they matter at current cadence.

**`data/recorder.py` dataset-handle caching.** The recorder resolves
`self.h5_file["control/..."]` ~938 times per flush; each is an HDF5 link
traversal. Measured against a real recording:

```
h5py __getitem__ ×940:  uncached = 12.36 ms    cached = 0.038 ms   (325× faster)
```

Resolving handles once in `_create_datasets()` into a dict removes 12.3 ms per
flush. But flushes fire every `flush_every: 30` frames ≈ 2.3 s at current
cadence, so this is a **0.6% duty cycle** — zero-risk, near-zero payoff today.
Revisit if the loop ever reaches 30 Hz.

**`topdown_recording_interval_frames: 3`** — costs an extra bridge GET + decode
every third frame. The config comment already says to raise it when chasing
higher control Hz. Set to `0` for pure performance runs.

**Blind `time.sleep(self.frame_interval)`** at six sites in
`av_stack/orchestrator.py::run` (≈3729, 3772, 3805, 3856, 3862, 3867). When a
packet isn't ready the loop sleeps a *full* frame interval (33 ms at
`target_loop_hz: 30`) rather than retrying tightly, amplifying latency on every
miss.

### Refuted hypothesis — the recorder is not a bottleneck

`data/recorder.py` is 12,074 lines: `_create_datasets()` is 4,627 lines of 938
hand-written `create_dataset` calls, and `_write_control_commands()` is 3,657
lines declaring ~500 parallel lists. It looks like the obvious culprit.

It measures at `perf_hdf5_write_ms` p50 = **0.01 ms** in-loop, and ~13.6 ms of
GIL-holding work on the background flush thread every 2.3 s. Total impact well
under 1%.

Recorded here so nobody re-derives the same wrong hypothesis from line count.
(The file is still a maintainability problem — the 6-location pattern — but that
is a separate concern from performance.)

---

## Lockstep — the structural fix

Every mature AV simulator solves slow-host rendering the same way, and it is not
faster hardware.

The stack currently runs the simulator in **real-time mode**: Unity renders on a
wall clock and the stack scrambles to keep up. On constrained hardware that
converts into a *data-quality* problem — 6.7 FPS, 9-second-stale frames,
degraded control authority.

The alternative is **synchronous / lockstep** mode: the simulator advances a
fixed Δt and *waits* for the client. A slow machine then costs wall-clock time
and nothing else — physics, sensor timing, and control cadence stay correct.

Prior art:

- **AirSim** — lockstep "causes the simulator to not use a realtime clock, but
  instead advances the clock in steps with each sensor update sent to the
  controller. This way the controller thinks time is progressing smoothly no
  matter how long it takes the simulator to really process that update loop...
  AirSim can be used on slow machines that cannot process updates quickly."
- **CARLA** — synchronous mode "becomes specially relevant with slow client
  applications... the simulator waits until the client is ready to continue."
  With a hard caveat: *"Always run the simulator at fixed time-step when using
  the synchronous mode. Otherwise the physics engine will try to recompute at
  once all the time spent waiting for the client, this usually results in
  inconsistent or not very realistic physics."* CARLA also documents that
  GPU sensors (cameras) lag CPU sensors by a couple of frames — directly
  relevant to the temporal-sync fragile area in `CLAUDE.md`.
- **Unity** — supports this natively via `Time.captureDeltaTime`, which
  "decouples wall clock time from simulation time... `Time.time` increases at an
  interval of `captureDeltaTime` regardless of real time and the duration of a
  frame." Unity's own Perception package builds deterministic multi-sensor
  capture on exactly this primitive.
- **AWSIM** (Tier IV — the closest peer to this project) ships a user-facing
  Time Scale control and documents dropping to ×0.50 to reduce rendering delay.

### What it would take here

The stack is already structured for it: the bridge is request/response and the
orchestrator has an explicit per-frame boundary at `_process_frame`. Unity would
set `Time.captureDeltaTime = 1/30`, render one frame, publish, and block on a
step-ack from the orchestrator instead of free-running. `Time.fixedDeltaTime`
must be pinned in the same change (see the CARLA caveat above).

Estimated cost: a 60 s scenario would take roughly 140 s wall-clock on this Mac
Mini, and produce a clean 30 FPS recording with no stale frames and no queue
backlog.

### What it would unblock

- Nightly Unity seeding becomes viable on this hardware — which is the
  prerequisite for the 91-night frozen lateral sweep and the 89-night ACC
  blackout (`project_sweep_trajectory_flags`, `project_acc_sweep_baseline`).
- The acc-sweep pre-flight cadence gate (`8e95382`) becomes unnecessary —
  cadence stops being a function of machine load.
- `project_cadence_13fps` ("~13 FPS is normal now") stops being true by
  construction.

### The trade-off — state it before adopting

Lockstep gives up wall-clock realism, so it **cannot** catch timing bugs that
only appear under genuine real-time pressure. The
`feedback_solver_cold_start_determinism` work and the temporal-sync fragile area
live exactly there. Standard practice is to keep both modes and reserve
real-time for deliberate timing tests.

---

## Recommended order

1. ~~Finding 1 — FIFO staleness~~ **CLOSED 2026-08-12, not a bug.**
   Left T-PERF-METRIC-1 and T-PERF-METRIC-2 behind.
2. ~~Finding 2 — GPU contention~~ **CLOSED 2026-08-12, refuted by A/B.**
   Keep `use_gpu: true`.
3. **Finding 4a — reactivate the Unity Editor licence.** Human action. Blocks
   every build; the highest-value single act available right now.
4. **T-UNITY-SKIP-CLEAN (4b)** — one-line fix, restores the ability to run
   without a build even when 4a is unresolved.
5. **Re-seed recordings.** With 4b worked around, runs succeed *today*. Seeding
   the 6 lateral tracks and 14 ACC scenarios ends the 91/89-night blackout and
   unblocks `T-ACC-TRIAGE-B`.
6. **Re-examine the launchd context.** Unity does 60 FPS interactively and
   6.7 FPS under launchd. That delta — not the hardware — is what the acc-sweep
   pre-flight gate has been reacting to for 94 nights.
7. **Lockstep** — still worth scoping, but its urgency drops sharply now that
   Unity is known to hit 60 FPS interactively. It is now an option for
   *determinism*, not a rescue for slow hardware.

Finding 3 is not worth doing until the loop is fast enough for it to register.

## Tooling gap

There is no `/perf` skill. `tools/analyze/cadence_breakdown.py` is a good tool
that this session located only by grepping. It deserves a skill wrapper so
cadence attribution is a first-class move rather than a rediscovery.
