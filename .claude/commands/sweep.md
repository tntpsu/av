Run e2e on all lateral base tracks (or a subset) and compare against baselines to detect regressions.

**Scope:** lateral base tracks ONLY. ACC scenarios in `tracks/scenarios/*.yml` are evaluated by `/acc-sweep` (sibling skill), which uses different gate criteria (per-scenario `Expected:` headers) and a different verdict shape (PASS/FAIL/WARN per scenario, not score-deltas vs frozen baselines).

The user's request is: $ARGUMENTS

## Step 1 — Parse arguments

- No args → run all 6 tracks: s_loop, highway_65, hairpin_15, sweeping_highway, mixed_radius, hill_highway
- Track names → run only those (e.g., "s_loop mixed_radius")
- "--quick" → skip builds, just analyze latest recordings per track
- "--dry-run" → show what would run without executing

## Step 2 — Read baselines

```bash
cat tests/fixtures/scoring_baselines.json
```

Extract per-track baseline scores.

## Step 3 — Run e2e on each track

Run tracks in this order with rebuilds between batches:

```bash
# Batch 1 (full rebuild): tracks 1-3
./start_av_stack.sh --camera-stride 22 --duration 60 --track-yaml tracks/<track1>.yml
./start_av_stack.sh --skip-unity-build-if-clean --camera-stride 22 --duration 60 --track-yaml tracks/<track2>.yml
./start_av_stack.sh --skip-unity-build-if-clean --camera-stride 22 --duration 60 --track-yaml tracks/<track3>.yml

# Batch 2 (rebuild): tracks 4-6
./start_av_stack.sh --camera-stride 22 --duration 60 --track-yaml tracks/<track4>.yml
./start_av_stack.sh --skip-unity-build-if-clean --camera-stride 22 --duration 60 --track-yaml tracks/<track5>.yml
./start_av_stack.sh --skip-unity-build-if-clean --camera-stride 22 --duration 60 --track-yaml tracks/<track6>.yml
```

**Every run of a sweep passes `--camera-stride 22`** (1 camera image in 22 kept — 45 MB instead of ~1 GB per run; the
stack sees every frame and the score is unchanged). Leave it off only for a run you will replay through
`replay_perception*.py` / `counterfactual_layer_swap.py`. The launcher refuses to start (exit 3) with under 15 GB free:
stop the sweep and report it — do not pass `--min-free-gb 0`.

After each run, verify recording > 500KB and > 200 frames before continuing.

**Guards:**
- s_loop is non-looping — use `--duration 60`
- **Unity health protocol (CRITICAL):**
  - Force a full player rebuild before the FIRST run (no `--skip-unity-build-if-clean` on first track)
  - After every 3 tracks, force another rebuild to prevent segfaults
  - If recording < 500KB or < 200 frames → Unity health issue → rebuild and retry
  - If 2 consecutive failures on same track → skip that track, note as "UNITY HEALTH FAIL"
  - Unity segfaults after ~36 consecutive launch/kill cycles — a full sweep of 6 tracks
    with retries could hit this limit. If you see exit code 139, stop and rebuild.

After the FIRST recording, verify config reached runtime:
```bash
python3 -c "import h5py,json; f=h5py.File('<recording>','r'); c=json.loads(f['meta/runtime_config_json'][0]); lat=c.get('control',{}).get('lateral',{}); lon=c.get('control',{}).get('longitudinal',{}); acc=c.get('acc',{}); vp=c.get('trajectory',{}).get('velocity_profiler',{}); print('formula_enabled:', lat.get('pp_curve_local_floor_formula_enabled')); print('profile_enabled:', lat.get('pp_steering_profile_enabled')); print('speed_drag_gain:', lon.get('speed_drag_gain'), '| radar_range_offset_m:', acc.get('radar_range_offset_m'), '| cutout_requires_no_lead:', acc.get('cutout_requires_no_lead'), '| a_lat_tracking_budget_g:', vp.get('a_lat_tracking_budget_g')); tr=c.get('trajectory',{}); print('speed_owner_mode:', tr.get('speed_owner_mode'), '| lateral_accel_budget_g:', tr.get('lateral_accel_budget_g'), '| accel_tracking_measured_accel_source:', lon.get('accel_tracking_measured_accel_source'), '| measured_jerk_cap_enabled:', lon.get('measured_jerk_cap_enabled'))"
```
If either lateral flag shows `None` or `False` when expected `True` → config wiring issue. Stop and fix before continuing.
The longitudinal / ACC / profiler keys are in the snapshot since 2026-09-26 (recordings before
that show `None` for them — that is a snapshot gap, not a wiring failure). Expected today:
`speed_drag_gain: 0.0`, `radar_range_offset_m: 4.43`, `cutout_requires_no_lead: True`,
`a_lat_tracking_budget_g: 0.05` (the controller tracking budget — a different key from the
speed owner's), `speed_owner_mode: unified_profile`, `lateral_accel_budget_g: 0.12` (since 11-19),
`accel_tracking_measured_accel_source: same_filter`, `measured_jerk_cap_enabled: False` (since 11-05).
These keys, not the file's mtime versus a commit time, say which controller a recording sampled
(`feedback_uncommitted_config_in_recording_snapshot`).

After each run, analyze, then append the score to the suite ledger (the only place score history survives — reports are
overwritten nightly and recordings are pruned after 14 days):
```bash
python3 tools/analyze/analyze_drive_overall.py <recording>
python3 tools/analyze/suite_history.py record <recording>
```

## Step 4 — Compare against baselines

For each track, extract:
- Overall score
- Layer scores (Safety, Trajectory, Control, Perception, LongitudinalComfort, SignalIntegrity)
- E-stop count
- Key issues
- **Speed Utilisation — vs allowed median and "% under 0.70"** from the
  `SPEED UTILISATION (report-only)` section. Add a `Util` column to the report
  table and one line naming the binding cap when a track is under 0.85. This is
  Since 2026-10-11 this IS scored: the `SpeedCompliance` layer (8 %) applies the
  all-layers-≥ 95 rule like any other layer (T-SCORE-SPEED-COMPLIANCE). Since the unified
  speed profile (0.12 g, 2026-11-19) every base track reads ≥ 99 on it; a track under 95 is a
  finding — name the binding owner (`control/speed_owner_binding`), do NOT tune.
  Baselines re-frozen 2026-11-23 on the ride-height start pose (display AWAKE): s_loop 99.5,
  highway_65 100.0, hairpin_15 99.3, sweeping_highway 99.9, mixed_radius 99.7, hill_highway 99.6.
  A delta against a report written before 2026-11-22 is a baseline change, not a system change;
  a recording with `vehicle/spawn_at_ride_height` = 0 is the legacy start pose (whole-run scores
  compare within 0.06, the first second does not).

Compare against baselines from `tests/fixtures/scoring_baselines.json`.

## Step 5 — Gate evaluation

**PASS criteria (ALL must hold):**
- No track dropped > 2 pts overall vs baseline
- No new e-stops (that weren't in baseline)
- **No layer below 95 on any track** (per `feedback_layer_score_threshold` memory: 60/80 is too lenient — all layers must be ≥ 95 to genuinely pass)

**Flag criteria (warnings, not failures):**
- Any track dropped > 1 pt overall
- Any layer between 90 and 95 (drift-warning band — investigate before it crosses gate threshold)

## Step 6 — Output

```
CROSS-TRACK SWEEP
═══════════════════════════════════════════════════════════════
Track            Baseline    Now     Delta    Gate
s_loop           <base>      <now>   <delta>  PASS/FAIL/FLAG
highway_65       <base>      <now>   <delta>  PASS/FAIL/FLAG
mixed_radius     <base>      <now>   <delta>  PASS/FAIL/FLAG
sweeping_highway <base>      <now>   <delta>  PASS/FAIL/FLAG
hairpin_15       <base>      <now>   <delta>  PASS/FAIL/FLAG
hill_highway     <base>      <now>   <delta>  PASS/FAIL/FLAG
═══════════════════════════════════════════════════════════════
GATE: PASS / FAIL

TREND (python3 tools/analyze/suite_history.py report --family lateral): per track Δ vs the median of the
previous 5 runs on the same scorer, LAYER_DROP / REGRESSION / CONTRACT_FAIL flags, and the suite-by-day roll-up.
A REGRESSION here with a flat baseline delta means the frozen baseline is stale, not that the stack is fine.

Regressions (> 2 pts): <list or "none">
New e-stops: <list or "none">
Flags (> 1 pt): <list or "none">

If FAIL:
  → /diagnose <regressed_track> to investigate
  → Revert changes before promoting

If PASS:
  → Safe to commit and push
  → Run /log-fix to record any fixes applied
```

## When to use `/revalidate` instead

`/sweep` runs fresh Unity on every track — expensive. If the change you're validating is a **scoring code change** (e.g., a new penalty formula, a gate threshold shift) and the controller/trajectory code is untouched, `/revalidate --golden` re-scores the existing golden recordings under the new scoring code without burning Unity cycles and classifies each layer's delta as pipeline-drift vs controller-change. Use `/sweep` when the controller changed; use `/revalidate` when only the scoring changed; use both when both changed.

## References
- Baselines: `tests/fixtures/scoring_baselines.json`
- Track YAMLs: `tracks/*.yml`
- Analysis: `tools/analyze/analyze_drive_overall.py`
- Gate thresholds: `tools/scoring_registry.py`
- Scoring-only complement: `/revalidate`
