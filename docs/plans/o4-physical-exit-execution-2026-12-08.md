# O4 physical exit execution and qualification

Authorized goal: reach the correct lane and physically complete a simulated exit with and without traffic. A blocked, late or unsafe preparation must remain on the mainline and report a missed/aborted exit. On-ramp merging follows this goal. The eight cases and unchanged physical/quality gates are in `o4-controlled-exit-cases-2026-12-07.md`.

## Implementation sequence

1. Install one source-bound union pavement/paint mesh with a pavement collider, using the existing road physics material. Keep branch reporting paths pinned to the same connected geometry. Native road/chart changes are metadata/measurement context; they cannot move the car, change velocity, enable a GT follower or write steering.
2. Add an optional mandatory adjacent-lane request to the existing lane-change planner. Route purpose can replace discretionary utility, while MOBIL leader/follower safety, road crossing rules, speed validity, physical sizing, confirmation, dwell and reachable abort remain unchanged. No request leaves existing behavior identical. Check complete fresh declared front/side/rear coverage before any requested commit.
3. Adapt the validated joint observer to the existing camera-feedback contract. Maintain one authoritative state, causal native own/image epochs and declared ideal scalar simulator-GNSS assistance. Transform full covariance through the connection, preserve unresolved paint IDs and original image provenance, and activate a destination chart only after a genuinely new accepted image passes existing eligibility limits. Chart choice supplies no observed-membership or route-completion evidence.
4. Supply the same continuous map/path and camera-derived state to every existing steering writer. Rebuild mapped speed/curvature preview consistently at an atomic road transition; retain gains, laws and limits. Command road/target metadata survives camera and inter-frame delivery and cannot renew a stale deadline.
5. Record active route intent through the existing route telemetry and media reader contract, with passive records remaining strict and byte-compatible. Independent grading reconstructs actual world/body footprint, physical gore, lane preparation, traffic and exit progress from raw recorded native physics—not controller road labels. Expired/unknown camera state requests the existing controlled stop, without truth steering.
6. Run bounded development pilots, diagnose and retain first failures, then freeze code/model/maps/actors/durations for independent qualification. Require the eight cases in both display regimes, matched baseline/feature comparisons, original39×2regression and normal loading/rollback checks. Each failed/invalid attempt remains preserved; no qualifying capture is used to tune or train.
7. Run full Python regression and isolated timing, native tests/player build, update documentation and append verified improvement lessons after the code commit. Push the authorized checkpoints and verify exact-head CI before closing the goal.

The normal mainline camera-led mode remains the rollback. No CNN retraining, speed expansion, gain changes, scoring relaxation or new physical rear/side sensor is included. Rear/side traffic remains declared simulated assistance. The earlier free-lane fixture’s SignalIntegrity87.9849 failure remains unqualified; actual exit fixtures must meet their own unchanged gates.


## Development status before final qualification

The frozen CNN remains unchanged. Latest source-frozen development pilots pass the traffic exit, blocked refusal and actual post-commit accelerating-follower abort. Fresh mainline pilots pass awake99.2832% and asleep99.2489% native moving camera-command availability; the latest asleep traffic exit is99.4420%. These are development results, not final holdout credit. Every earlier failed/invalid attempt is retained.

Implementation repairs preserve the original limits: centered pose increments prevent near-zero optimizer trust-radius starvation; the joint-only analytic derivative uses the same projection/interpolation objective, robust loss, bounds and evaluation budget. Source-bound diagonal gore markings can explain unresolved observed pixels but never anchor a lane or road membership. Batching disconnected-segment distance queries preserves hypotheses, state availability and joint means on1,220 retained development frames. Missing coherent exit packets keep the existing bounded inter-frame writer alive instead of waiting a full camera period; future images wait for a measured own epoch without restamping or extending their deadline.

The paint-loss case uses a distinct3m-on/2m-off surface specification rather than duplicating the other cases'3m-on/1m-off paint. Pavement is identical; actual visible dashed support falls from75% to60%. All cases still require the same physical, uncertainty, source, native-age, camera availability, comfort and score limits. A runtime chart/route label never establishes completion. Root front/side/rear traffic is explicit simulated assistance; branch rear/side coverage remains unknown and cannot authorize new lane changes or merging.


## First final round and timing repair

**O4 physical exits — final qualification pending:** First final round passed15/16; awake mainline camera-command availability98.98989898989899% failed the unchanged99% gate. All captures and that failure remain retained. A diagnosed91.3ms cyclic-cleanup pause now runs on the startup-owned long-lived heap while parked; dynamic cleanup stays enabled. Fresh repaired development passes awake mainline99.4331%, asleep mainline99.6802% and asleep traffic exit99.6361%, with unchanged physical/source/uncertainty/comfort/score limits. Full7,273 Python tests, four isolated timing checks and44native tests pass. A fresh eight×two exit round, matched comparisons, original39×two matrix, loading/rollback probes and exact-head CI remain required. Reports: `data/reports/o4_exit_runtime_gc_development_2026_12_08.json` and `data/reports/o4_exit_execution_qualification_round1_2026_12_08.json`. No final driving qualification or default change is claimed.


## Focused results and test timing, 2026-12-08

**O4 physical exits — focused qualification passes; full sweep tonight:** All16physical exit cases pass in both displays, as do all10feature-on matched comparisons. All10feature-off fork comparators fail and remain reported. The18valid original highway recordings pass partial analysis;60original cells and4default/rollback probes remain. Two display-interrupted recordings are retained without credit. The user requested selective daytime checks and a separate full qualification tonight; the one-time21:00EST task resumes the prepared frozen continuation. Tested executable head9fa283c has exact-head CI success; full7,273Python/four isolated timing/44native checks pass. No CNN/gain/speed/gate/default change. Root rear/side traffic is declared simulator assistance; branch rear/side remains unknown. Full milestone completion, publication and exact-final-head CI remain pending. Report: `data/reports/o4_exit_execution_focused_2026_12_08.json`.

During design, test the changed maneuvers and relevant safety-negative cases. A complete fresh39×two driving matrix is a milestone qualification gate, not an every-edit design loop. The user explicitly chose a separate one-time run tonight, preserving the tested source and the18valid highway captures. The normal nightly jobs recheck existing recordings and allow at most2fresh lateral/5fresh traffic runs; they do not automatically supply the full matrix. Documentation-only checkpoints preserve valid frozen capture credit; executable source drift requires a new appropriate qualification.


## Final registered driving qualification

**O4 physical exits — qualified in registered simulation:** All16physical exit cases pass across awake/asleep displays, including traffic, blocked/late refusal, curved/sparse-paint branches and post-commit accelerating-follower abort. All10feature-on matched candidates,78original highway cells and4default/rollback probes pass (108required cells). All10feature-off fork comparators fail and remain reported; the first final round's98.9899% native-delivery miss is also preserved. Required-cell minimum native camera-command availability99.0819%, minimum layer95.8776; exit empirical3sigma minimum100.0000%, maximum lateral-estimation error0.03161m. Published108byte-identical qualifying recordings. The frozen CNN, controller gains, speeds, source/uncertainty/freshness/comfort/scoring limits and normal mainline default remain unchanged. Exit execution is explicit opt-in. Root rear/side traffic still uses declared simulator assistance; branch rear/side remains unknown, with no new branch lane-change or merge authority. Full7,273Python/four isolated timing/44native tests pass; tested code9fa283c has exact-head CI success. Final evidence-commit CI is the remaining ship check. Report: `data/reports/o4_exit_execution_qualification_2026_12_08.json`. Next O4 slice: on-ramp merging.

| Display/case | Result | Native camera availability | Physical exit complete | Prepared before boundary |
|---|---|---:|---|---|
| awake_intended_exit | PASS | 99.726215% | True | True |
| awake_traffic_exit | PASS | 99.470199% | True | True |
| awake_stay_mainline | PASS | 99.314286% | False | True |
| awake_blocked_exit | PASS | 99.950150% | False | False |
| awake_late_missed_exit | PASS | 100.000000% | False | False |
| awake_curved_exit | PASS | 99.634369% | True | True |
| awake_taper_paint_loss | PASS | 99.627561% | True | True |
| awake_follower_abort | PASS | 99.950323% | False | False |
| asleep_intended_exit | PASS | 99.937811% | True | True |
| asleep_traffic_exit | PASS | 99.877150% | True | True |
| asleep_stay_mainline | PASS | 99.787911% | False | True |
| asleep_blocked_exit | PASS | 100.000000% | False | False |
| asleep_late_missed_exit | PASS | 100.000000% | False | False |
| asleep_curved_exit | PASS | 99.655172% | True | True |
| asleep_taper_paint_loss | PASS | 99.653979% | True | True |
| asleep_follower_abort | PASS | 99.954833% | False | False |

The evidence bundle preserves prospective source/model/player/asset pins, first-attempt receipts, all case assessments, the existing A/B summaries, helper source snapshots and local full/native test proofs. Failed feature-off comparators are excluded from the108qualifying raw copies. Runtime chart flags remain non-certifying; completion is established by independent world/body/pavement/gore grading. Final evidence-commit CI is verified separately to avoid embedding a commit’s own hash inside itself.

Both original recordings and published copies remain available as independent APFS copies, with every byte hash verified before atomic replacement. Sharing immutable storage blocks recovers about29GiB without removing a recording, comparator or failed attempt. Storage audit: `data/reports/o4_exit_evidence_storage_2026_12_08.json`; publication administration and final integrity checks: `data/reports/o4_exit_publication_admin_20261208/`.
