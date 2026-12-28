# Exit source-history repair

Status: implemented and freshly model-qualified on `0db732a`; enabled driving remains NOT_MET (2026-12-13). B05 remains active; B06 remains next. Preserve the previous failed candidate, source bundle, raw recording and sidecars.

The end goal is the existing exit-coordination outcome: slow behind the blocker, use a suitable opening promptly, complete the exit, or satisfy the registered refusal/recovery controls. This source repair alone does not establish that outcome.

## Mechanism and implementation

The retained first enabled run has a140 ms interval in which speed drops from 6.0142 to 5.6689 m/s. Holding the old speed reproduces its station prior within 1.36e-7 m, overpredicting native station by 0.027845 m and causing localization innovation 47.20. A real orchestrator fixture shows the history request began after the early sample was already ingested, excluding the previous-frame gap.

Before early-frame ingestion, request actual buffered native history from the prior estimator epoch. Admit only validated samples before the early frame and no later than the response's verified native endpoint; the original owner still ingests the early endpoint. The existing post-CNN refresh retains its purpose. The interframe writer opts into history on its existing latest-state request. One adapter sorts/deduplicates samples, validates independent sensors before odometer mutation and preserves causal source bounds. Initial/teleport handling stays with the existing owner; missing samples are never synthesized.

The change adds one bounded pre-frame history request. It does not remove the measured75–110 ms synchronous assessment cost. Actual delivery, physical maneuver performance and sustained source availability must be checked live; no latency pass follows from these offline checks.

## Offline acceptance

The 176 affected checks cover both writers, joint localization under braking, future/out-of-order/duplicate/malformed inputs, unavailable stops, original image identity, observer continuity, qualification/replay and controller references. The braking comparison keeps every numerical gate: endpoint-only propagation rejects localization while measured intermediate samples allow it. No interpolation correction, new timer, new driving gate, controller gain, forecast step or neural weight is introduced.

The first full Python run points at a different, pruned routine recording pool and retains one old climb odometer invariant failure. The unchanged baseline's preserved 324-recording pool passes that contract; this candidate uses a file-reference view of that same baseline cohort, without deleting or relabeling any recording. Full/isolated/golden and final-head CI receipts must be retained before using the candidate. Historical rescoring is not fresh driving evidence.

## Native validation sequence (steps 1–3 completed 2026-12-13)

1. Verify final source/configuration/model/player/maps and acquire from a dedicated new private player copy with a distinct exact backup. Never launch an archived qualified app or permit an implicit build. Reserve complete output costs, including prediction sidecars, above the existing 15 GiB floor. Keep the protected nightly window and sequential acquisition policy.
2. Freeze a new prospective independent model holdout: yield-behind 120 s, available-gap 90 s and braking-follow 120 s, each awake/asleep. Keep the original 1.2 m/s future speed policy, other error bounds, 50ms integration, domain and physical/source/uncertainty/comfort/scoring gates. Exclude every earlier development/qualification recording from new independent credit. Stop and retain functional failures without an unchanged retry.
3. The current C3 receipt remains valid only for its prior source. This repair changes `av_stack/orchestrator.py`, a model producer identity member. Do not substitute a rewritten receipt or enable new admission until the new six-cell qualification passes.
4. Then freeze the changed 120 s enabled/off identical-world comparison in both display regimes, starting with awake enabled and grading before further acquisition. Preserve current confirmation/recovery owners and the independent original-source replay/early-commit requirements. Continue required threat, refusal, recovery and unaffected controls only after the positive works.
5. Freeze and complete the applicable full release campaign separately overnight before closing B05 or starting physical B06 execution. Routine nightly rescoring does not replace it.

Seven new native captures are retained: six independent model checks PASS, then the first enabled traffic exit NOT_MET with zero commits/no exit and 96.1601% camera command availability below 99%. Both source versions and failures are preserved. The other three comparison arms were not run. No production deployment, enabled driving pass or completed milestone is claimed. See the [fresh evidence](../../data/reports/o4_exit_source_history_2026_12_13/summary.json) and [bounded continuation](exit-coordination-next-2026-12-13.md).
