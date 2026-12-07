# Camera-to-command timing — 2026-12-06

All six fresh phase-aware metadata qualification cells pass with unchanged neural weights, configuration, control laws and scoring thresholds. Runtime steering is still `lane_model`. This closes command/image identity and measured application timing; uncertainty, lane identity and shared camera feedback remain active work.

The Python journal allocates a session/command ID before queueing, freezes the selected image/own-vehicle source clocks, and records send, HTTP outcome and queue supersession. Unity separately records receipt, Update input copy after the existing slew, and first physics-input use after parking/wheel guards. Pending and copied identities stay distinct. Held GET commands do not refresh first application time; the active-physics snapshot exposes growing sampled image age. Both asynchronous journals and final tails are recorded; sequence gaps, conflicting IDs and unavailable authority remain visible. Mid-run commands not observed before a newer receipt are distinguished from incomplete tails. No source image or application epoch is guessed from a host clock.

## Preserved misses and actual clock convention

The original first launch failed before a drive because a new import preceded standalone repository-path bootstrap. Moving the import and an isolated `python -I .../orchestrator.py --help` regression fix that boundary. The next campaign stopped after its first drive because the checker incorrectly required global monotonic `Time.timeAsDouble` across mixed callback types. The raw trace kept the correct older command active when a newer receipt occurred before fixed catch-up in the same render frame.

Unity documents that [timeAsDouble](https://docs.unity3d.com/6000.4/Documentation/ScriptReference/Time-timeAsDouble.html) reports frame time outside FixedUpdate and fixed time inside it; [fixedTimeAsDouble](https://docs.unity3d.com/6000.4/Documentation/ScriptReference/Time-fixedTimeAsDouble.html) advances through fixed steps. The checker now validates fixed epochs/frame counts across events and non-Fixed frame time separately, plus exact per-command causal stage ordering. True component-clock reversals, phase errors, source mismatches and event gaps still fail. No numeric bar, offset or floor was relaxed. A separate diagnostic replay resolves the 82 phase-check errors, while the original verdict remains NOT_MET. The new six-case source-frozen campaign is the qualifying evidence.

## Fresh first-attempt results

| Road | Display | Images | Applied commands (camera / inter-frame) | First pose-age p95 / max (ms) | Held sampled pose-age p95 / max (ms) |
|---|---|---:|---:|---:|---:|
| highway_65 | awake | 1304 | 659 / 641 | 160.0 / 220.0 | 180.0 / 280.0 |
| hairpin_15 | awake | 1297 | 915 / 308 | 160.0 / 220.0 | 180.0 / 240.0 |
| hill_highway | awake | 1314 | 682 / 625 | 160.0 / 220.0 | 180.0 / 240.0 |
| highway_65 | asleep | 1265 | 851 / 458 | 160.0 / 260.0 | 180.0 / 240.0 |
| hairpin_15 | asleep | 1267 | 1022 / 218 | 140.0 / 240.0 | 180.0 / 240.0 |
| hill_highway | asleep | 1275 | 885 / 459 | 160.0 / 240.0 | 180.0 / 240.0 |

Totals: 7,722 selected images, 7,723 first physics-input commands with complete verified primary-source/stage chains, both writers exercised on every road/regime, no event gaps/conflicting claims. Every scored layer is at least95; lane delivery>=99%, measured accuracy coverage>=95%, zero collision/e-stop/lintFAIL and no physical asleep wake. All original warnings remain in the canonical JSON.

These are observed pose ages, with separate render-capture delays and host queue/HTTP timings retained in each result. Most first applications are120–160ms after the image pose epoch; sampled held ages reach roughly180ms at p95. Startup/tails exceed the provisional200ms observer cap in some cases. That cap remains a research limit, and this data does not establish camera-control readiness. Initial inference/readiness must be handled before a candidate launches from rest or issues a rolling start. Controller state epoch and remaining delivery uncertainty must be stated explicitly so existing identified actuator/heading lead is not double compensated.

Validation: 6 Unity EditMode tests, 6,714 full non-timing tests (16 skips/8 xfails;98.68s), isolated4passes+existing1XPASS(4.28s). A real standalone-launch regression and synthetic early receipt plus true clock/identity poison cases are included. C#actuation equations are unchanged. Canonical evidence: `data/reports/perception_command_clock_validation_2026-12-06.json`; full local artifacts and preserved misses are in the three command-clock workspace directories. Scratch captures stay outside production history.

Next: identify/calibrate motion and image uncertainty on development data, freeze independent validation and candidate freshness policy; preserve boundary identity through maneuvers; connect one typed estimate to every active controller/confidence/stale/behavior path; qualify paired comparisons and39cases in each display regime before promotion and O4exit/merge work.
