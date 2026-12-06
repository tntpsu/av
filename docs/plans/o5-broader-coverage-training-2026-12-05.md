# O5 broader coverage and training-label preparation — 2026-12-05

Preregistered before fresh drives. Continue the user-authorized O5 work after the seven lane-change/abort cases passed both regimes. Keep the active April checkpoint and controller/scorer defaults unchanged.

## Coverage matrix and order

Phase 1 (32 first attempts): C2/C3/C5/C6/C7 corridor following, H8 curve catch-up, G1/G2 grade following/stopping, six lateral base tracks, L2 and C1; once each asleep and awake. Use the scenario registry's own YAML/overlay/start/duration (base 60 s; H8/G1/G2/C2/C3/C5/C7/L2 90 s; C6/C1 120 s).

Phase 2 (22): the remaining A1/A2 and H2/H3/H4/H5/H6/H7/H9/H10/H11, both regimes, registry durations. Phase 3 (10): the five registered full I-79 section files, both regimes, up to 430 s each, ending naturally at the geometry stop where appropriate. This plus the earlier seven-case/14-cell result covers every currently registered scenario/base/corridor; legacy highway_3lane and hill_g1_v2 pool IDs are not extra current registry cases.

Every launch uses the production pool, source-declared start, no experimental override, nearest_pair/lane_model_width. Force rebuild at the first and every sixth launch in each phase, refuse an occupied bridge, no force-displacement. Camera stride 22 normally; awake C1/L2 and the full corridor sections use stride 1 for training inputs. Close the owned test browser. No tests, label generation, inference replays, training or encoding during a live drive; light source editing may proceed. Keep the nightly 02:00–05:30 window free. Each phase saves its results/commands/logs incrementally and stops on a new failure; no hidden retries or overwriting first attempts.

## Gates

Prove both perception switches and cadence from each recording: asleep/free-running versus awake-mixed or awake-regular/vsync-locked. Require >=500 frames and >=95% of nominal duration. For full open-road sections, an earlier natural geometry end is valid only with `track_end_reach` PASS, run-end reason `track_end_open_path`, and >=90% of the plan-view path reached. A short failed/truncated run is not a pass.

All eight layers >=95, measured lane accuracy with >=95% valid coverage, pair delivery >=99%, zero collisions/e-stops/lint FAIL. Every warning stays reported. Known throttle_band/map-odometer warnings on hairpin/hill remain distinct from quality and cannot be silently called clean.

Lane-change cases use the existing lane-change scenario gate unchanged; no FAIL accepted. Following cases use the ACC CLI's existing arrays, score and post-convergence helper, plus the explicit Expected headers: active ACC evidence, TTC >=2 s, header-required detection >=95%, post-convergence equilibrium RMSE <=10 m where stated, startup-inclusive <=35 m where stated, no lane changes on C2/C3/C5/C6/C7, rollback/standstill contract lints. H8's explicit zero engagement edges/no hunting and jerk <=15 m/s^3 remain separate from its continuous composite trend and any known composite WARN. Reject/free-flow cases must show the candidates and rejection reasons specified in their headers, not merely inactive ACC. No numerical threshold, score weight or acceptance criterion is changed in this work.

## Training preparation

Audit the old paint-colour labels and pixel-level ground-truth inputs. Implement a separate, versioned geometry-aware preparation path with placeholder rejection, hood/occlusion handling, explicit class semantics and drive-level held-out splits. Validate projection against recorded Unity screen fiducials and inspect overlays on the observed missing-left-edge case, curves, grades and traffic before starting any candidate training. Do not manufacture a solid line through dash gaps or label occluded paint as visible. Keep candidate datasets/checkpoints separate from the active dataset/checkpoint. Any training must use a reproducible bounded run and a held-out evaluation; live promotion still requires both-regime validation. Code and pilot artifacts are reviewable before an active checkpoint can change.
