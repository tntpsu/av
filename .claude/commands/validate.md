Run acceptance gate checks for a recording or suite, and return a structured PASS/FAIL verdict.

The user's request is: $ARGUMENTS

**Validation scope:** Read `docs/agent/testing.md` before choosing live runs. Use focused changed-behavior, safety-negative and representative-control checks during design, with required code tests and relevant display regimes. Reserve the complete frozen driving matrix for separate unattended milestone qualification, normally overnight. Routine nightly rescoring is different coverage. Report targeted success separately from milestone completion.

## Step 1 — Determine what to validate

Parse $ARGUMENTS:
- If a `.h5` path is given → validate that specific recording
- If "latest" or no recording given → use latest recording (`ls -t data/recordings/*.h5 | head -1`)
- If `--suite <name>` → batch-validate all scenarios in that suite (see `.claude/docs/scenario_registry.md`)
- If `--gate comfort` → only run comfort gates
- If `--gate acc` → only run ACC gates
- If `--gate scoring` → only run scoring regression
- Default (no flag) → run all applicable gates on the selected recording or explicitly requested suite; this does not expand a design check into a fresh full driving campaign

## Step 2 — Run the tests

### Always run Tier 1 comfort gate tests (fast, ~0.3s, no Unity):
```bash
pytest tests/test_comfort_gate_replay.py -v -k "Synthetic or Boundary"
```

### If `full` or `scoring` gate set:
```bash
pytest tests/test_scoring_regression.py -v
```

### If a live recording is available:
```bash
python3 tools/analyze/run_gate_and_triage.py <recording>
python3 tools/analyze/analyze_drive_overall.py <recording>
```

### If the recording is an ACC scenario (check: `vehicle/acc_active` field exists and has non-zero values):
```bash
python3 tools/analyze/acc_pipeline_analysis.py --file <recording>
```

## Step 3 — Extract gate values

From the `analyze_drive_overall.py` output, extract:
- Overall score
- Accel P95 (m/s²)
- Jerk P95 (m/s³)
- Lateral RMSE (m)
- Centered frames (%)
- Emergency stops (count)
- ACC: TTC min (s), Gap RMSE (m), Collision count, Radar detection rate (%)

## Step 4 — Evaluate against gates

### Standard comfort gates (from `tools/scoring_registry.py`):
- Accel P95 ≤ 3.0 m/s²
- Jerk P95 ≤ 6.0 m/s³
- Lateral P95 ≤ 0.40 m
- Centered frames ≥ 70%
- Emergency stops = 0

### ACC promotion gates:
- Collisions = 0
- TTC min ≥ 2.0s
- Gap RMSE ≤ 0.5m
- Jerk P95 ≤ 4.0 m/s³
- Radar detection rate ≥ 95%
- Lateral regression vs baseline ≤ 0.5 pts

### Scoring regression drift checks:
- Overall score within ±tolerance of frozen baseline
- Every layer score ≥60 and Trajectory ≥80 are historical drift-test floors only
- A good live run and milestone qualification still require every applicable layer at `LAYER_SCORE_MIN_PASS` from `tools/scoring_registry.py` (currently 95), plus the active contract's other gates. Passing 60/80 does not establish qualification.

## Step 5 — Output validation report

```
VALIDATION REPORT — <recording or suite>
==========================================
OVERALL: PASS / FAIL for the selected scope
MILESTONE QUALIFICATION: PASS / FAIL / PENDING

Comfort Gates:
  [PASS/FAIL] Accel P95:     <value> m/s²  / 3.0
  [PASS/FAIL] Jerk P95:      <value> m/s³  / 6.0
  [PASS/FAIL] Lateral P95:   <value> m     / 0.40
  [PASS/FAIL] Centered:      <value>%      / 70%
  [PASS/FAIL] E-stops:       <count>       / 0

ACC Gates (if applicable):
  [PASS/FAIL] Collisions:    <count>       / 0
  [PASS/FAIL] TTC min:       <value>s      / 2.0
  [PASS/FAIL] Gap RMSE:      <value>m      / 0.5
  [PASS/FAIL] Jerk P95 ACC:  <value> m/s³  / 4.0
  [PASS/FAIL] Radar det.:    <value>%      / 95%

Scoring:
  [PASS/FAIL] Overall score: <value>       / baseline ± tolerance
  [PASS/FAIL] All applicable layers: <values> / LAYER_SCORE_MIN_PASS

NEXT STEPS (if FAIL):
  - /diagnose <recording>   → identify root cause
  - /trace <event_type>     → inspect signal chain
  - /run --suite <suite>    → re-run after fix
```

Gate thresholds: `tools/scoring_registry.py`
Scenario registry: `.claude/docs/scenario_registry.md`
