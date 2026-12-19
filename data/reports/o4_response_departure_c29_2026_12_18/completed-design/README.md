# C29 controlled departure and continuation — selective design PASS

All six original 210-second simulator development cases pass the complete physical, camera/source, uncertainty, model-error, native/signal, comfort and scoring gates. Two actual lane changes complete and continue in lane 2; four controls remain in lane 1. The two display regimes pass. There are 128,890 correlated future comparisons and zero original-envelope violations. These samples are not independent trials.

| Display | Driver response | Departure permission | Actual changes | Future comparisons | Violations | Native camera availability |
| --- | --- | --- | --- | --- | --- | --- |
| awake | open | on | 1 | 2,069 | 0 | 99.804178% |
| awake | hold | on | 0 | 31,920 | 0 | 99.803193% |
| awake | open | off | 0 | 30,480 | 0 | 99.850905% |
| asleep | open | on | 1 | 2,068 | 0 | 99.919566% |
| asleep | hold | on | 0 | 31,873 | 0 | 99.880739% |
| asleep | open | off | 0 | 30,480 | 0 | 99.724843% |

Minimum camera availability is 99.724843% against 99%; every one of the five empirical three-sigma coverages is 100%; maximum lateral estimation error is 0.030246 m against0.10 m. The minimum scored layer is 99.599817 against 95. No collision, unsafe gap, prohibited crossing, pavement or gore failure occurs.

Runtime 7001975/native 55c42e0 and grader 7d13113 have exact-source green CI 326/328. Final local checks: 8,464 Python passes,16 skips and 8 known xfails; 4 isolated timing passes plus an existing XPASS; 83 scoring/comfort/witness checks; 54 focused source/compatibility checks; 108 campaign guards. The 169 native tests and player bytes are reused under complete 225 native-input/189 player-file hash equality; no new native execution was needed for the scorer-only correction. All 1,597 original runtime sources, 1,183 grader inputs and their independent copies were verified after capture. The artifact manifest verifies3,131 files (4,961,115,238 bytes).

The valid first acquisition had a false SignalIntegrity deduction from the unused PP heading gate while direct MPC owned the command. Its original failed assessment is preserved. Only the offline metric changed: all 107 approach rows and numeric gates remain, incomplete/transition/PP sources stay on the legacy check, and raw PP rates remain visible. A separately frozen corrected assessment reuses that unchanged valid source; the other five captures are fresh on the original runtime and original registered cases. Every original failure and unlaunched retired draft remains explicit. The [original failed assessment](../metric-limit-failure/summary.json) and corrected results are separate.

This is a three-car, straight, wide-gap 9 m/s laboratory milestone. Camera lateral feedback, ideal scalar simulator-GNSS/map station, simulated own sensors and complete simulated traffic observations remain declared assistance. The native ego limit is a monitored operating assumption, not a proof about arbitrary PhysX impulses. Forecasts still supply no new model/default/exit authority. Independent response-model qualification, heavy-traffic exits and full B05 remain open.

Next: [C30 actual reachable-return characterization](../../../../docs/plans/response-return-c30-2026-12-18.md). After that, independent holdouts (the current 36-cell reader is a floor), response-aware traffic-exit integration and full B05 qualification precede on-ramps. The full highway matrix remains a separately scheduled frozen campaign.

See [summary](summary.json), [artifact hashes](artifact-hashes.json), source manifests and per-case original-gate reports. Verify exact final publication-head CI separately before declaring the milestone complete. No merge or default promotion is authorized.
