# Traffic-exit correction candidate

This draft corrects a radar closing-rate sign error shared by the live and predicted velocity-profile constraints. Both reuse the existing ACC lead-speed estimate. Live admission also skips recovery work only after a blocked departure; a passing departure still requires its independent recovery. No numeric safety, time, model-error, freshness, uncertainty, comfort or scoring limit changes.

The [offline diagnosis](offline-diagnosis.json) is saved-state development evidence only: corrected future motion remains blocked, and no fresh driving credit follows. Blocked live assessment takes about 44–45 ms versus 88 ms with unused recovery, with identical primary results. Runtime source is isolated from qualified `0db732a` and its retained failed drive.

Initial affected checks: 179 pass. Historical/parity checks: 28 pass. Current profile/scoring/comfort checks: 73 pass, including a corrected-production stop-and-go pass within the unchanged six-second limit and no collision. These groups overlap. Isolated timing: four pass plus one existing XPASS. The first full run retained six failures in dated numeric reproductions. Those fixtures now explicitly retain their original erroneous profile producer, with all old assertions intact; current harness parity and driving checks use the corrected default. The complete local suite is being repeated and exact-head hosted CI is pending.

Fresh source-bound six-cell model qualification, enabled traffic exit, matched comparisons, threats/recovery/controls and broader overnight release remain required. No promotion or completed B05 is claimed. See the [bounded plan](../../../docs/plans/traffic-exit-lead-speed-2026-12-13.md).
