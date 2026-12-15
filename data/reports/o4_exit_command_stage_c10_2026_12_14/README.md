# C10 command publication design checkpoint

B05 remains open before B06. C9's failed enabled recording and all original gates are retained. C10 changes ordering and source ownership around assessment; it does not change predictor arithmetic, CNN, controllers, scene, horizon or thresholds.

The pre-fix deterministic harness reproduces wait→PID→send. The implementation sends valid current-lane C0 before a source-bound assessment from frozen actual pre-control owners, then steps the existing planner once. It preserves current image/native-pose identity, command first throttle/brake, original feedback deadline and immutable sent feedback. Failures cannot supply a cached later-frame pass. The real steering hook and synthetic dispatcher/planner/PID/coupled-assessment regressions are covered; these checks grant no native driving credit.

Local checks PASS:35staging,7,763full Python(16skip/8xfail),4isolated timing+one existingXPASS,66scoring/comfort and5SSDguards.189appfiles/129native dependencies match with independent active/backup copies;49native source tests reused under equality;8MBHDF readback PASS. See local-checks.json and the original-hash-bound log copies. Runtime arithmetic/source passed the full suite; a subsequent test-only fixture-budget isolation and deterministic200ms budget test pass the35focused checks. Fresh native/model/CI results remain pending. The prospective plan requires1198 old hashes excluded, six fresh model checks and exact runtime CI before one enabled awake attempt; a functional failure stops unchanged retries. Comparisons, remaining causal/control families and separate full release remain open.

See the [implementation plan](../../../docs/plans/exit-command-stage-c10-2026-12-14.md).
