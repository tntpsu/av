# Script Runbook

## Camera worker and perception measurements

Use an isolated development checkout. The [worker study](plans/surround-worker-2026-12-31.md)
uses actual readback files from the [camera budget](#surround-camera-compute-budget).
Build the native codec and C# replay in an unused local directory. The example uses the
Apple Silicon Homebrew libjpeg-turbo install and the matching Unity installation.
No compiled library belongs in the checked-in Unity project.

```bash
MONO="$(dirname "$UNITY")/../Resources/Scripting/MonoBleedingEdge/bin"
JPEG=/opt/homebrew/opt/jpeg-turbo
LIB="$SCRATCH/libCameraWorker.dylib"
/usr/bin/clang++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread -dynamiclib \
  -I"$JPEG/include" tools/benchmarks/camera_worker.cpp "$JPEG/lib/libturbojpeg.a" -o "$LIB"
"$MONO/mcs" -warnaserror -out:"$SCRATCH/WorkerReplay.exe" \
  tools/benchmarks/CameraWorker.cs tools/benchmarks/CameraWorkerReplay.cs
venv/bin/python -B -m pytest -q tests/test_camera_worker.py tests/test_camera_readiness.py tests/test_surround_budget.py tests/test_surround_tracking.py
```

First compare the identical images and encoder with and without the worker. The input
is the eight-second render-only directory. Add `--radar` with an independent
development `degraded-scans.jsonl.gz` for separate radar cost. Set the BLAS,
OpenMP and Accelerate thread counts to one. Run only on a host free for the measurement.

```bash
venv/bin/python -B -m tools.benchmarks.camera_pipeline "$SCRATCH/render" "$LIB" \
  "$SCRATCH/paired" --seconds 8 --pipeline --mono "$MONO/mono" --adapter "$SCRATCH/WorkerReplay.exe"
```

For the private Unity comparison, follow the same host checks and cutoff rules
as the camera budget. The launcher imports into a private project first. When
the import process exits, it starts a fresh editor using the same Library. The
observer starts after the reference images exist. It must complete the
[startup checks](plans/surround-readiness-2027-01-01.md) before camera traffic
begins. Do not start a second observer. Use `--serial-library` in place of
`--worker-library` and a new folder for the serial control. The explicit
`--producer-only` option limits the probe to the codec and supplies no model or
memory clearance.

```bash
venv/bin/python -B -m tools.benchmarks.run_surround_budget "$SCRATCH/native" \
  --editor "$UNITY" --seconds 8 --stop-by "$STOP" --worker-library "$LIB"
```

Keep the source, library, timings, packet journal, decoded observations, counters,
three memory traces and summaries. Check `render/prime.json`, `readiness.json`,
`audit.json` and `observation-summary.json` together. A successful process exit
only indicates that measurements completed. A pressure warning, swap increase,
warmup miss or missing output keeps the corresponding screen on hold. The
native tick column `encode_ms` includes the managed copy and handoff. Read
the asynchronous encoding and pickup durations from packet timestamps. The
observer's `pipe_ms` measures file transfer and polling in this mode. Report
the camera time to lane fits alongside producer timing, warmups, overwritten
frames, invalid frames and stale results. A static pass cannot promote the worker.

To isolate memory use without starting Unity, replay the verified packet
journal once under the same host window checks. Use a trusted local codec and
meter. This command measures the Python observer PID in the monitor's
`editor_bytes` column. The acquisition labels on the generic process launcher
still say editor. The only job launched here is offline replay.

```bash
venv/bin/python -B - "$SCRATCH/native" "$LIB" "$SCRATCH/observer-only" "$STOP" <<'PY'
from datetime import datetime
from pathlib import Path
import shutil, sys, time
from tools.benchmarks.camera_readiness import memory_series
from tools.benchmarks.run_surround_budget import measure
source, library, out = (Path(arg).resolve() for arg in sys.argv[1:4])
stop = datetime.fromisoformat(sys.argv[4]).timestamp()
if stop - time.time() < 160:
    raise SystemExit("Insufficient replay window")
out.mkdir()
shutil.copy2(source / "monitor", out / "monitor")
measure([sys.executable, "-B", "-m", "tools.benchmarks.replay_camera_memory",
         str(source), str(library), str(out / "control.json")], out, stop)
print(memory_series(out / "host.csv"))
PY
```

This control uses a single clock offset to preserve the recorded packet spacing
and delays late processing without resetting the stream. Verify the input audit
digest, image count, stale count, mask matches and pressure alongside the Unity
run. Do not use replay timings as evidence of live render or transfer latency.

## Standalone camera memory comparison

Use the [standalone protocol](plans/standalone-camera-memory-2027-01-01.md)
in an isolated development checkout during a free daytime window. Follow
the [camera worker build instructions](#camera-worker-and-perception-measurements)
for the library and environment. Use a local scratch disk and an absolute
ISO timestamp with offset for `STOP`. Confirm the host is available, reserve
time for the complete sequence, and yield immediately to scheduled jobs.
No editor or other player should be running during the measurement.
Never point these commands at the active player, qualification inputs or
recording directories.

```bash
LAB="$SCRATCH/lab"
venv/bin/python -B -m pytest -q tests/test_camera_player_memory.py tests/test_camera_readiness.py tests/test_camera_worker.py tests/test_surround_budget.py tests/test_surround_tracking.py
venv/bin/python -B -m tools.benchmarks.run_camera_player build "$LAB" \
  --editor "$UNITY" --library "$LIB" --stop-by "$STOP"
venv/bin/python -B -m tools.benchmarks.run_camera_player smoke "$LAB" \
  --out "$SCRATCH/pair-smoke" --stop-by "$STOP"
venv/bin/python -B -m tools.benchmarks.run_camera_player compare "$LAB" \
  --out "$SCRATCH/four-processes" --stop-by "$STOP"
```

The build command copies the project, excludes automatic play, moves the
adapter into the temporary runtime assembly and bakes an isolated scene.
Keep the generated app local. Use the same build across both layouts.
Review `build.json`, `plan.json`, each arm's `result.json` and `comparison.json`.
Retain the journals, image references, calibration, observer, process samples,
tick timings, logs and unsuccessful attempts for review.

A smoke pair only validates acquisition. For the full comparison inspect
`extra_bytes`, `pressure_and_swap_clear`, `decoded_and_timely` and
`exact_references` separately. `memory_clear` also requires exact frame
agreement. A completed measurement can still have a hold. The standard
monitor's `editor_bytes` column refers to the monitored PID, here the
standalone player or its observer. The player process is recorded under
the shared launcher's `editor` key. Never sum independent peak footprints.

## Moving-camera fixtures and visual track replay

The [moving camera study](plans/moving-camera-study-2027-01-01.md) is an offline design check. Use a separate graphics-only Editor copy, local fresh output paths, the shared AV host lock, the protected disk reserves and an explicit cutoff before active qualification. Never install these scripts into a driving project or use qualification drives as training material.

1. Use `tools.benchmarks.run_surround_budget.prepare(project, out)` in a fresh external directory. This copies the assets, settings, packages and Editor helpers without automatic playback. Warm the copy once with the Editor in batch mode using `-executeMethod JunctionMountedCameraCLI.FreezeSources -junctionSources <new-pins-file>`. Wait for a successful exit. Then copy `tools/benchmarks/MovingCameraCLI.cs` into the copy's `Assets/Scripts/Editor`.
2. Use `run_surround_budget.measure` with a fresh monitor directory and the absolute stop time for each batch invocation. Supply the matching Unity executable, `-batchmode -projectPath <private-copy> -logFile <new-log> -executeMethod MovingCameraCLI.Run -budgetTrack <absolute-map-path> -budgetOutput <unused-render-directory> -motionCases <mode>`. Use `smoke` first, then `development`, both with `tracks/exits/o4_heavy_exit.yml`. Use `transfer` with `tracks/highway_3lane.yml` after freezing detector weights. Verify Editor exit, rig, map digest and `finished.txt`. These are scripted poses in Edit Mode. The timeline represents simulated exposure times.
3. Use the resulting `rgb` and `labels` directories under each render root. Keep them intact for evaluation. The first root contains training episodes 0–3 and review episodes 4–7. The second contains only 4–7 on a different road. Set `DEV`, `TRANSFER` and `OUT` to separate absolute paths outside the repository. Create only the parent `OUT`. Run the following commands serially. Select CPU instead of MPS for a separate CPU experiment.

```sh
venv/bin/python -B -m tools.benchmarks.moving_lanes "$DEV" "$OUT/lanes"
venv/bin/python -B -m tools.benchmarks.moving_vehicles "$DEV" "$OUT/detector" --device mps
venv/bin/python -B -m tools.benchmarks.review_moving_vehicles "$DEV" "$OUT/detector" "$OUT/tracks"
venv/bin/python -B -m tools.benchmarks.moving_lanes "$TRANSFER" "$OUT/lanes-transfer" --transfer
venv/bin/python -B -m tools.benchmarks.moving_vehicles "$TRANSFER" "$OUT/detector-transfer" --device mps --frozen "$OUT/detector"
venv/bin/python -B -m tools.benchmarks.review_moving_vehicles "$TRANSFER" "$OUT/detector-transfer" "$OUT/tracks-transfer"
venv/bin/python -B -m pytest -q tests/test_moving_camera.py tests/test_image_tracks.py tests/test_perception_lane_assignment.py
```

Check scene counts, label integrity and both decoder support ranges. Retain each `plan.json`, checkpoint, raw detections, track history and `summary.json`. A missing image must never count as a negative vehicle observation or clear space. Compare exact replays only with the same bytes, device, seeds and weights. Independent Editor renders can differ.

## Distant vehicle detection and track continuity

Use the [moving-camera procedure](#moving-camera-fixtures-and-visual-track-replay) in a private project for the [distance experiment](plans/distant-vehicle-study-2027-01-01.md). Do not add this rig to a driving build. Keep the AV lock, cutoff and qualification storage reservations in force throughout development work. Use unused folders for every output.

1. Use the previous development render root as `DEV` and its original single-output detector checkpoint as `BASE`. Render `range-train` and `range-pairs` separately on `tracks/exits/o4_heavy_exit.yml`, saving their respective render roots in `TRAIN` and `PAIRS`. Both contain only training episodes. Set `OUT` to a fresh parent directory.
2. Train once and retain the result. Freeze both checkpoints, rig source, models, timing policy, evaluator and maps before rendering review cases. Use the same candidate on both maps.
3. Generate `range-exit` on the exit map and `range-highway` on `tracks/highway_3lane.yml`. Set `EXIT` and `HIGHWAY` to the new render roots, keeping the independent `stations.csv` labels with each set. The station table never enters estimation. Use `TRANSFER` for the previous three-lane transfer set.

```sh
venv/bin/python -B -m tools.benchmarks.train_distant_vehicles "$DEV" "$TRAIN" "$PAIRS" "$OUT/model" --device mps
# After freezing and rendering the review sets
venv/bin/python -B -m tools.benchmarks.distant_vehicle_study "$EXIT" "$BASE" "$OUT/model/vehicle.pt" "$OUT/exit" --kind distance --device mps
venv/bin/python -B -m tools.benchmarks.distant_vehicle_study "$HIGHWAY" "$BASE" "$OUT/model/vehicle.pt" "$OUT/highway" --kind distance --device mps
venv/bin/python -B -m tools.benchmarks.review_distant_tracks "$EXIT" "$OUT/exit" "$OUT/exit-distance.json"
venv/bin/python -B -m tools.benchmarks.review_distant_tracks "$HIGHWAY" "$OUT/highway" "$OUT/highway-distance.json"
venv/bin/python -B -m tools.benchmarks.distant_vehicle_study "$DEV" "$BASE" "$OUT/model/vehicle.pt" "$OUT/original-exit" --kind development --device mps
venv/bin/python -B -m tools.benchmarks.distant_vehicle_study "$TRANSFER" "$BASE" "$OUT/model/vehicle.pt" "$OUT/original-highway" --kind transfer --device mps
venv/bin/python -B -m pytest -q tests/test_distant_vehicles.py tests/test_image_tracks.py tests/test_moving_camera.py
```

The comparison writes a plan, detection files, nine separate track histories, a summary and output hashes per root. The `detector` arm uses the previous association and velocity rules with the new boxes. The `candidate` arm also enables the short motion fit. Compare their paired errors on identical exposures. Keep the dropped slots, missed objects, false positives and interruptions in the report. Model weights and rendered inputs stay local.

## Capability dashboard

At a milestone review, update the dated [Markdown snapshot](agent/capability_dashboard.md) first. Keep candidate and historical evidence distinct. Each register row needs a stable ID, group, observable capability, status, evidence limits, next step and local Markdown source. Keep the three signal comparisons tied to the studies that measured them.

Run `venv/bin/python -B -m tools.capability_dashboard` to refresh the [interactive file](agent/capability_dashboard.html) in place. Open it locally to search or filter, or read the Markdown table on GitHub. Run `venv/bin/python -B -m tools.capability_dashboard --check` to verify links and generated content without writing. Neither command reads a live queue or launches the simulator.

## Paired rear cameras and offline radar fusion

Follow the [private Edit Mode procedure](#moving-camera-fixtures-and-visual-track-replay) and [study boundaries](plans/rear-camera-fusion-2027-01-01.md). Keep the same exclusive host lock, absolute stop time and storage reserve. Do not modify a qualification build. Use the frozen two-output distance checkpoint for `WEIGHTS`. Render `rear-exit` and `pass-exit` on `tracks/exits/o4_heavy_exit.yml`, then `rear-highway` and `pass-highway` on `tracks/highway_3lane.yml`. Verify Editor and monitor exits and the map digest each time. Each render root contains the ordinary four views, a simultaneous `rear640` subtree and `rig.csv`. Only the straight pass runs supply `bodies.csv`.

Set `RENDER` to each completed render root and use a different new `PAIRED` output each time. Use the second command only for a pass root and its corresponding paired result, with a new `FUSION` path.

```bash
venv/bin/python -B -m tools.benchmarks.rear_camera_study "$RENDER" "$WEIGHTS" "$PAIRED" --device mps
venv/bin/python -B -m tools.benchmarks.fusion_study "$RENDER" "$PAIRED" "$FUSION" --draws 10
venv/bin/python -B -m pytest -q tests/test_surround_fusion.py tests/test_surround_tracking.py tests/test_image_tracks.py tests/test_distant_vehicles.py tests/test_moving_camera.py
```

Compare native and shared-label results in the paired summary. Review the frozen packet and output hashes, per-episode transitions in the fusion summary and paired fault samples in `additional_draws.json`. Keep misses, unverified links, incorrect links and ID changes distinct. Reproduce the primary inference with `fusion_study.replay` using only the scene schedule, anonymous packet list, calibrated camera box rows and camera fault mode. Keep imagery, detections and sensor traces outside the repository.

For the [visual identity follow-up](plans/visual-continuity-2027-01-01.md), reuse a completed pass review with ten draws. Keep its files unchanged. Select a new `CONTINUITY` output and repeat separately on the other highway.

```bash
venv/bin/python -B -m tools.benchmarks.continuity_study "$RENDER" "$PAIRED" "$FUSION" "$CONTINUITY" --extra 10
venv/bin/python -B -m pytest -q tests/test_visual_continuity.py tests/test_surround_fusion.py tests/test_surround_tracking.py
```

Compare draws 0–9 and 100–109 separately in `results.json`. Report handoffs, unchanged radar IDs, lost support, wrong or unverified matches, label changes and camera-only evidence separately. The same images recur across all draws. Preserve the baseline and observer hashes with each review.

## Curved passes and reacquisition

Follow the [private moving-camera procedure](#moving-camera-fixtures-and-visual-track-replay) with the same host lock, stop time and storage reserve. Use `rejoin-exit` with `tracks/exits/o4_heavy_exit.yml` and `rejoin-highway` with `tracks/highway_3lane.yml`. Keep the private Editor copy outside the candidate and never enter Play Mode. Verify Editor and monitor exits and the map digest. Each output includes paired side images under `wide`, a high-resolution rear view, solo labels and a motion table.

For each render root, use the [frozen rear checkpoint](plans/rear-camera-fusion-2027-01-01.md), fresh output folders and the following commands.

```bash
venv/bin/python -B -m tools.benchmarks.reacquisition_images "$RENDER" "$WEIGHTS" "$IMAGES" --device mps
venv/bin/python -B -m tools.benchmarks.reacquisition_study "$RENDER" "$IMAGES" "$REVIEW" --draws 10 --first-draw 310
venv/bin/python -B -m tools.benchmarks.reacquisition_study "$RENDER" "$IMAGES" "$REPEAT" --draws 10 --first-draw 410
venv/bin/python -B -m pytest -q tests/test_reacquisition.py tests/test_visual_continuity.py tests/test_surround_fusion.py tests/test_image_tracks.py
```

Compare the four observer and camera combinations in `summary.json`. Separate unchanged radar identity, possible history matches, wrong or unknown joins and the actual occluded targets. Report both ahead and behind coverage and preserve the per-draw files and hashes. The [study](plans/pass-reacquisition-2027-01-01.md) explains the shared scenes. Recreate earlier source-pinned reviews on their original revision.

## Full-size traffic and synchronized outages

For the [recovery study](plans/surround-recovery-2027-01-01.md), follow the [private moving-camera procedure](#moving-camera-fixtures-and-visual-track-replay) under the same host lock, stop deadline and disk reserve. Run the two maps sequentially with `scaled-exit` on `tracks/exits/o4_heavy_exit.yml` and `scaled-highway` on `tracks/highway_3lane.yml`. Keep Play Mode off and verify the editor and monitor exits, map hash, `dimensions.csv`, actor yaw and `balanced/rig.csv`. The older `rejoin-*` modes reproduce the undersized fixture.

For each render root use fresh output paths. Check the detector digest against the study before starting. The RGB tool automatically includes the revised side views on scaled inputs.

```bash
venv/bin/python -B -m tools.benchmarks.reacquisition_images "$RENDER" "$WEIGHTS" "$IMAGES" --device mps
venv/bin/python -B -m tools.benchmarks.recovery_study "$RENDER" "$IMAGES" "$REVIEW" --draws 10 --first-draw 610
venv/bin/python -B -m pytest -q tests/test_surround_recovery.py tests/test_reacquisition.py tests/test_visual_continuity.py tests/test_surround_fusion.py
```

Inspect `geometry.json` and each `draw-*.json` before aggregating `summary.json` across maps. Compare overlap once per scene. Report recovery for all physical vehicles and those with verified support during the preceding 300 ms. Retain misses, ID changes and interruptions. Check wrong and unverified reports, expired IDs, empty roads and the blind interval separately. The review toggles restart only in the offline observer.

## Tracking full-size passing pairs

Use the [full-size traffic procedure](#full-size-traffic-and-synchronized-outages) in a private Edit Mode copy with the shared host lock, storage reserve and cutoff. The original inputs use `scaled-exit` and `scaled-highway`. For the new layouts use `follow-exit` and `follow-highway` on the corresponding maps. Preserve the actual `MovingCameraCLI.cs` source and `exit.json` with the editor and monitor exit codes alongside each render directory. Verify both maps, the image inventory and the same frozen detector before replay.

For each road use the RGB tool above to create paired detections, or reuse the matching verified ones. Keep separate output directories. The [study](plans/full-size-pass-history-2027-01-01.md) records the layout and noise comparisons.

```bash
venv/bin/python -B -m tools.benchmarks.pass_history_study "$ORIGINAL_RENDER" "$ORIGINAL_IMAGES" "$ORIGINAL_REVIEW" --draws 10 --first-draw 710
venv/bin/python -B -m tools.benchmarks.pass_history_study "$NEW_RENDER" "$NEW_IMAGES" "$NEW_REVIEW" --draws 10 --first-draw 810
venv/bin/python -B -m pytest -q tests/test_pass_history.py tests/test_reacquisition.py tests/test_visual_continuity.py tests/test_surround_recovery.py
```

Review the paired handoffs, follower links, ambiguity, switches, interruptions and unchanged sensor support. Keep empty-road and complete-loss controls separate. No pre-loss identity may cross the total outage. Review any failed result in place before changing the candidate.

## Tracking three similar cars

Follow [the passing-pair procedure](#tracking-full-size-passing-pairs) for isolated rendering and the same detector. Retain the five-car `follow-exit` and `follow-highway` captures for the matched comparison. Render new `trio-exit` and `trio-highway` scenes on the corresponding maps. Use a separate new output path for each road and run. Never import these scenes into the qualification job.

```bash
venv/bin/python -B -m tools.benchmarks.pass_history_study "$NEW_RENDER" "$NEW_IMAGES" "$BLOCKER_OUT" --review blocker --draws 10 --first-draw 810
venv/bin/python -B -m tools.benchmarks.pass_history_study "$TRIO_RENDER" "$TRIO_IMAGES" "$DIAGNOSTIC_OUT" --review trio --draws 10 --first-draw 1010
venv/bin/python -B -m tools.benchmarks.pass_history_study "$TRIO_RENDER" "$TRIO_IMAGES" "$FINAL_OUT" --review trio --draws 10 --first-draw 1110
venv/bin/python -B -m pytest -q tests/test_blocker_evidence.py tests/test_pass_history.py tests/test_reacquisition.py tests/test_visual_continuity.py
```

Both new modes reject merged boxes before updating either identity history. Only the revised observer uses the additional geometry and interrupted-return checks in `perception/blocker_evidence.py`. The default `history` mode preserves the prior study. Check every result inventory, paired report counts, verified blockers and outage controls. Review the per-pair order decisions from `tools/benchmarks/vehicle_order.py` against the [three-car results](plans/three-car-order-2027-01-01.md). Keep missing evidence in the denominator.

## Camera and radar coverage on curves

Reuse the verified [three-car and passing-pair renders](#tracking-three-similar-cars), matching balanced detections and the identical frozen RGB weights. Use new output directories per map in the isolated development checkout. The overlap comparison runs on CPU. It needs no fresh Unity capture.

```bash
venv/bin/python -B -m tools.benchmarks.pass_history_study "$TRIO_RENDER" "$TRIO_IMAGES" "$MATCHED_OUT" --review trio --overlap-weights "$WEIGHTS" --draws 10 --first-draw 1110
venv/bin/python -B -m tools.benchmarks.pass_history_study "$NEW_RENDER" "$NEW_IMAGES" "$CONTROL_OUT" --review blocker --overlap-weights "$WEIGHTS" --draws 10 --first-draw 810
venv/bin/python -B -m tools.benchmarks.pass_history_study "$TRIO_RENDER" "$TRIO_IMAGES" "$FRESH_OUT" --review trio --overlap-weights "$WEIGHTS" --draws 10 --first-draw 1210
venv/bin/python -B -m pytest -q tests/test_curve_overlap.py tests/test_blocker_evidence.py tests/test_surround_tracking.py tests/test_surround_fusion.py tests/test_surround_recovery.py
```

In `tools/benchmarks/curve_overlap.py`, the baseline arm reproduces the previous blocker observer. The vision arm adds `perception/rear_separation.py` and `perception/pass_overlap.py` on the same radar packets. The wide arm also selects the experimental radar calibration. Check the model and evidence hashes, `changes.json`, shared packet contents and independent scan hashes. Retain both gains and losses in joint support. Review identity errors, interruption counts, side-camera loss and complete blindness separately. Compare the [coverage results](plans/curved-pass-overlap-2027-01-01.md) without changing the qualification rig.

## Identity continuity and mixed vehicle passes

Use the existing [overlap comparison](#camera-and-radar-coverage-on-curves) from each road. Keep the same three-car renders, recorded detections, five-car controls and wide simulated radar. Use fresh output folders in the isolated development checkout. The comparisons run on CPU with no new capture.

```bash
venv/bin/python -B -m tools.benchmarks.identity_review "$TRIO_RENDER" "$TRIO_IMAGES" "$FRESH_OUT" "$MEASURED"
venv/bin/python -B -m tools.benchmarks.identity_review "$TRIO_RENDER" "$TRIO_IMAGES" "$FRESH_OUT" "$FRESH_NOISE" --first-draw 1310 --draws 10
venv/bin/python -B -m tools.benchmarks.identity_review "$NEW_RENDER" "$NEW_IMAGES" "$CONTROL_OUT" "$FIVE"
venv/bin/python -B -m tools.benchmarks.varied_passes "$TRIO_RENDER" "$TRIO_IMAGES" "$FRESH_OUT" "$MIXED" --first-draw 1510 --draws 5
venv/bin/python -B -m tools.benchmarks.varied_passes "$TRIO_RENDER" "$TRIO_IMAGES" "$FRESH_OUT" "$GUARDED" --first-draw 1410 --draws 1
venv/bin/python -B -m pytest -q tests/test_pass_history.py tests/test_varied_passes.py tests/test_curve_overlap.py tests/test_blocker_evidence.py tests/test_visual_continuity.py tests/test_reacquisition.py
```

The matched arm must reproduce the prior scores, order records, links, dropouts and scan hashes. Compare identical per-decision support across arms. Count the `retained` field in the per-trial `interruptions` records after checking the error totals. Interrupted reports stay missing. Check that no label crosses simultaneous loss. A failed association check writes a diagnostic inventory and exits nonzero.

The separate synthetic study uses `training/pass_variants.py` to change geometry and speeds on the stored paths. Keep the full 48 encounters across both roads. Review the occluded ticks, rejected front components, reports and physical order denominator alongside the [identity results](plans/identity-and-varied-passes-2027-01-01.md). To reproduce the known negative control separately, run the one-draw command with a new output folder and `--raw-front`. Expect an identity error. Preserve the failed result. Never use the synthetic boxes as RGB qualification evidence.

## Independent slowing and vehicle replacement

Use the frozen three-car input folders from the [identity replay](#identity-continuity-and-mixed-vehicle-passes). Compare the existing continuity observer against the opt-in slowing observer. Pass a fresh output directory for every road and draw range. The challenge runs the three size combinations on both bends and two same-sedan replacement controls per road.

```bash
venv/bin/python -B -m pytest -q tests/test_pass_history.py tests/test_follower_study.py tests/test_varied_passes.py tests/test_blocker_evidence.py tests/test_curve_overlap.py
venv/bin/python -B -m tools.benchmarks.varied_passes "$TRIO_RENDER" "$TRIO_IMAGES" "$FRESH_OUT" "$MATCHED" --slowing --challenge --first-draw 1510 --draws 5
venv/bin/python -B -m tools.benchmarks.varied_passes "$TRIO_RENDER" "$TRIO_IMAGES" "$FRESH_OUT" "$NEW_NOISE" --slowing --challenge --first-draw 1610 --draws 5
```

Use the [private moving-camera procedure](#moving-camera-fixtures-and-visual-track-replay) only when the acquisition host is free. Keep the overnight checkout, schedules, display and player unchanged. Use an isolated Editor project without AutoPlayScene or Play Mode. Render the four modes of `MovingCameraCLI.cs` sequentially under the host lock. Use `slowing-exit` and `replacement-exit` on `tracks/exits/o4_heavy_exit.yml`, then `slowing-highway` and `replacement-highway` on `tracks/highway_3lane.yml`. Preserve the renderer source, invocation, logs and exit receipts alongside each new render folder. Run the frozen detector and the grader separately for each mode.

```bash
venv/bin/python -B -m tools.benchmarks.reacquisition_images "$RENDER" "$WEIGHTS" "$IMAGES" --device mps
venv/bin/python -B -m tools.benchmarks.follower_study "$RENDER" "$IMAGES" "$WEIGHTS" "$RESULTS" --first-draw 1710 --draws 5
```

Check the station and pose logs, physical separation, obscured ticks, paired sensor support, errors, and per-trial interruptions. Count replacements only when two consecutive verified joint reports show each car in its own time window. Review lost side views, total sensor loss, straight passes and the empty road separately. Keep failed and unobserved cases. No synthetic layout earns fresh RGB credit. See the [design record](plans/independent-slowing-2027-01-01.md).

## Standalone perception and recorder benchmark

Use the camera-only player from the [memory comparison](#standalone-camera-memory-comparison). This is [Stage 1.5 development](plans/standalone-lane-pipeline-2027-01-01.md).
The observer runs a private HTTP relay bound to loopback, with only the two camera routes.
It records actual RGB and front fits with the isolated writer. Vehicle rows are stationary
placeholders with no controller or motion authority. Auxiliary lane inference exercises
compute only. Keep these development recordings outside any discovery or qualification pool.

Use a fresh development checkout and separate output folders. Verify the player build, host
availability, normal memory pressure, disk headroom including all protected reservations, and
a window long enough for capture and full HDF readback before each launch. Retain the same
thread limits as the camera worker experiment. Use an absolute local stop time with UTC offset.
The comparison takes four two-minute observations, each followed by a separate full readback.
Allow at least 25 minutes on the development Mac. Do not run it during qualification.

```bash
venv/bin/python -B -m pytest -q tests/test_perception_lane_assignment.py tests/test_camera_shadow.py
venv/bin/python -B -m tools.benchmarks.run_camera_shadow "$LAB" "$SCRATCH/smoke" "$STORAGE/smoke" --stop-by "$STOP" --smoke
venv/bin/python -B -m tools.benchmarks.run_camera_shadow "$LAB" "$SCRATCH/paired" "$STORAGE/paired" --stop-by "$STOP"
venv/bin/python -B -m tools.review_camera_shadow "$LAB" "$SCRATCH/paired" "$SCRATCH/measurements.json"
venv/bin/python -B -m tools.replay_lane_stability "$SCRATCH/paired" "$SCRATCH/stability.json"
```

Use existing `SCRATCH` and `STORAGE` parents with fresh output names. The four-process report
includes Unity, the observer, the bridge and the HDF writer. The original two-process
measurement in `standalone-checks.json` only covers the player and observer. Check individual
stale counts, frame coverage, process pressure, swap, render tails and camera age even if
the process exits successfully. Preserve the exact-reference result. Neither an offline
replay nor a stationary pass authorizes a driving change.

## Surround camera compute budget

[Stage 1.5](plans/surround-compute-budget-2026-12-31.md) is a development-only
graphics probe. Check the active qualification, free space, memory pressure and
display workload before starting. Use a separate checkout and an idle window.
Allow space for each disposable Unity import and leave time for cleanup before
scheduled jobs. The launcher has a time cutoff and cannot check the scheduler
for you. Never point it at a capture root. Use the matching macOS Unity Editor
with graphics, a valid license and the Apple command line tools. Run the two
commands separately and recheck availability in between.

```bash
venv/bin/python -B -m pytest -q tests/test_surround_budget.py tests/test_surround_tracking.py
# SCRATCH is an external working directory. Both output names must be unused.
# STOP is an ISO timestamp with offset chosen before the next reservation.
venv/bin/python -B -m tools.benchmarks.run_surround_budget "$SCRATCH/render" \
  --editor "$UNITY" --seconds 8 --stop-by "$STOP"
venv/bin/python -B -m tools.benchmarks.run_surround_budget "$SCRATCH/jpeg" \
  --editor "$UNITY" --seconds 8 --jpeg --stop-by "$STOP"
# Offline only. Run on the original benchmark revision.
venv/bin/python -B -m tools.benchmarks.surround_budget "$SCRATCH/render" --seconds 8
venv/bin/python -B -m tools.benchmarks.surround_budget "$SCRATCH/jpeg" --seconds 8
```

The launcher copies Assets, Packages and ProjectSettings to a new scratch
project, excluding AutoPlayScene and its metadata. That script otherwise starts
Play Mode on any `-executeMethod`. The benchmark lives outside the main
Unity tree. The C monitor samples the private Editor and whole host every
250 ms. Each output contains invocation, editor log, exit codes, exact probe
sources, clock conversion, host CSV, seven reference images, rig, ticks,
completion and audited JSON. Preserve partial runs separately. Compare the
rig and frame hashes between runs. The sample images are RGBA32 with row
zero at the bottom. Do not publish editor logs or absolute machine paths.

The auditor checks the source and track against this checkout, both exit codes,
image sizes, every numbered tick and view mask, cost accounting, host alignment
and both repetitions. It exits nonzero on malformed evidence. Read
`static_candidates` for the performance outcome of this one workload. An empty
list is a measured hold. No result here grants driving credit.

## Surrounding vehicle radar development

See the [plan and bounded results](plans/surround-perception-tracking-2026-12-31.md).
Use a separate checkout and new local destinations outside capture storage.
The development harness draws only synthetic scenes and accepts no driving
inputs. It never launches Unity. The first development set used seed
`2026123103` and 8 draws per family. The separate check used `2026123104`
and 12 draws. That check took about 28 MiB before replay copies. Match the
source and actor backend in the run plan for reproducibility.

```bash
venv/bin/python -B -m pytest -q tests/test_surround_tracking.py
venv/bin/python -B -m training.surround_study "$RUN" --seed 2026123104 --worlds 12
venv/bin/python -B -m training.surround_review "$RUN" "$HTML"
```

Each arm saves gzipped JSON lines of anonymous packets and tracks. Each
line resets the clock and starts a new encounter. Truth stays in a separate
file. The completion receipt binds the source plan, inputs, tracks and
metrics. Keep incomplete attempts and use new paths for new runs. The
interactive review opens locally and uses the stored fixture tracks.

Reproduce estimates in isolation with only the packet file and a new
output filename. Run the same check with `clean` for the ideal arm.

```bash
venv/bin/python -B -m perception.surround_replay "$RUN/degraded-scans.jsonl.gz" "$REPLAY"
cmp "$RUN/degraded-tracks.jsonl.gz" "$REPLAY"
```

Report both visible and total counts. An observed track has an actual update
at the latest capture. A coasting track carries older evidence projected
to the current time. Neither certifies a free lane. No history from this
experiment may silently replace a complete prediction input.

## Offline traffic forecast v2

See the [paired comparison and decision](plans/b05-traffic-forecast-v2-2026-12-31.md).
Work in the isolated checkout. Use a local workspace outside Git and capture
storage. The original dataset, audit, model, validation files and freeze
receipt must be available with their original source and numerical environment.
The default v1 digest identifies the December 31 release. No Unity process,
capture or driving config is required.

For a **new study**, choose a fresh seed and reserve new unseen scenario
families before fitting. December 31 used seed `2026123102` and 160 worlds
per family. The test split for that study is spent. Set `V1_DATA`, `V1_PROOF`,
`V1_RUN` to the original release paths. Set `DATA`, `PROOF`, `RUN` to new
destinations. Run from the repository root in Bash or Zsh.

```bash
paths=("$V1_DATA" "$V1_PROOF" "$V1_RUN" "$DATA" "$PROOF" "$RUN")
venv/bin/python -B -m training.traffic_v2_data "$DATA" --seed "$SEED" --worlds 160
venv/bin/python -B -m training.traffic_v2_audit "$DATA" "$V1_DATA" "$PROOF"
venv/bin/python -B -m training.traffic_v2_train "${paths[@]}"
venv/bin/python -B -m training.traffic_v2_evaluate freeze "${paths[@]}"
```

Save the printed freeze SHA-256 separately. Inspect validation metrics and
confirm the model choice before using the reserved test set once. The
`data_only.npz` control is for validation alone. Preserve partial attempts.

```bash
venv/bin/python -B -m training.traffic_v2_evaluate challenge "${paths[@]}" --freeze-sha256 "$FREEZE_SHA256"
```

For a completed study, use only the reporting command below with the
original six paths, the saved digest and a fresh output filename. It checks
the completion receipt and stored hashes without generating new predictions.

```bash
venv/bin/python -B -m training.traffic_v2_report "${paths[@]}" --freeze-sha256 "$FREEZE_SHA256" --output "$HTML"
venv/bin/python -B -m pytest -q tests/test_traffic_v2.py tests/test_traffic_forecast.py tests/test_traffic_dataset.py
```

For offline inference, use the v2 predictor because its residuals are
relative to the neutral IDM trajectory. Pass the same six paths as
`pathlib.Path` objects and the [original history shape](#offline-traffic-forecast).
The raw intervals do not include validation adjustments.

```python
from training.traffic_v2_train import Study, models, predict

study = Study(v1_data, v1_proof, v1_run, data, proof, run)
v1, v2 = models(study)
quantiles, probabilities = predict(v2, history)
```

## Offline traffic forecast

See the [first comparison](plans/b05-traffic-forecast-v1-2026-12-31.md).
Use the audited synthetic data described below, a new local run directory
outside Git and the capture area, and a CPU environment with NumPy and
scikit-learn. The first run used NumPy 2.4.4 and scikit-learn 1.8.0.
Run from the repository root. No simulator or scheduled job is involved.

```bash
venv/bin/python -B -m pytest -q tests/test_traffic_forecast.py tests/test_traffic_dataset.py
venv/bin/python -B -m training.traffic_train "$DATASET" "$AUDIT_JSON" "$RUN"
venv/bin/python -B -m training.traffic_evaluate freeze "$DATASET" "$AUDIT_JSON" "$RUN"
```

Review `validation/metrics.json` and save the printed SHA-256 of
`freeze.json` separately. Use only training and validation to select a
candidate. The December 31 test split has already been evaluated.
For a new study with fresh held-out worlds, run the following once
after final selection, using the previously recorded digest.

```bash
venv/bin/python -B -m training.traffic_evaluate challenge "$DATASET" "$AUDIT_JSON" "$RUN" --freeze-sha256 "$FREEZE_SHA256"
```

The evaluator reserves `test/` before loading test histories. Preserve
interruptions. Check `test/completed.json` and the hashes of `metrics.json`
and `predictions.npz` in that folder before reporting results.

For offline inference, pass three `pathlib.Path` objects and a batch of
complete histories shaped [N, 21, 9] in the dataset's feature order.

```python
from training.traffic_train import verified
from training.traffic_forest import predict

model = verified(dataset, audit_json, run)
quantiles, probabilities = predict(model, history)
```

Quantiles are [N, 3, 3, 3] in percentile (5, 50, 95), horizon (1, 3, 5 s)
and motion (distance traveled, speed, signed gap) order after the batch axis.
Probabilities are [N, 3, 4] by horizon and class (narrowing, steady, widening,
crossed). Validation interval adjustments apply only during scoring.
Keep the checkpoint and predictions offline. They have no driving authority.

## Offline traffic prediction data

Use fresh local destinations outside the capture and qualification directories.
No service, simulator, recording, model update or scheduled action is needed.
Keep generated files outside Git. The default draw takes about 97 MiB.
Use the same generator revision, simulation backend and configuration for verification.
For the explicit compiled backend, use the repository's existing actor kernel setup.

```bash
venv/bin/python -B -m training.traffic_dataset "$DATASET" --seed 20261231 --worlds 192
venv/bin/python -B -m training.traffic_audit "$DATASET" "$AUDIT_JSON"
venv/bin/python -B -m training.traffic_report "$DATASET" "$AUDIT_JSON" "$REPORT_DIR"
venv/bin/python -B -m pytest -q tests/test_traffic_dataset.py tests/test_driver_response_model.py tests/test_native_driver_response_reference.py tests/test_actor_motion_kernel.py tests/test_traffic_reactive_actors.py tests/test_exit_replay.py
```

Open `index.html` in the report directory. The report uses training data only.
A quick development check can set `--worlds 4` and use new destinations.
The audit can verify the raw files without starting a training job.

```python
from pathlib import Path
from training.traffic_audit import load_development

root = Path("../traffic-v1")
audit_file = Path("../audit.json")
history, motion, separation = load_development(root, audit_file)
val_history, val_motion, val_separation = load_development(root, audit_file, "validation")
```

Read the [data description](plans/b05-traffic-training-data-2026-12-31.md)
before fitting. The histories include simulator-assisted traffic observations.
No campaign recordings or independent qualification examples belong in this package.

## B05 decision replay and B06 preparation

Work outside all campaign and capture directories, using a new replay directory.
Supply exactly the development plans used for the original event catalog.
Keep local recordings, model receipts and generated data out of Git.

```bash
venv/bin/python -B -m tools.exit_replay "$REPLAY_DIR" "$DEV_LEDGER" "$CATALOG_DIR" "$PLAN_1" "$PLAN_2" "$PLAN_3" "$PLAN_4"
venv/bin/python -B -m tools.exit_replay_report "$REPLAY_DIR"
venv/bin/python -I -B tools/onramp_preparation.py "$NEW_OUTPUT_JSON"
venv/bin/python -B -m pytest -q tests/test_exit_replay.py tests/test_exit_event_review.py tests/test_multilane_exit_deck.py tests/test_multilane_exit_inputs.py tests/test_comfort_gate_replay.py
```

Open `Review.html` locally. The viewer embeds the traces and needs no server.
`Review.md` contains the concise report. `index.json` binds the drive traces,
`events.jsonl` and `examples.jsonl`. Use the latter only for review of
simulator-assisted histories and separate measured targets. See the
[event learning plan](plans/b05-event-learning-2026-12-31.md). The
[on-ramp harness](plans/b06-onramp-preparation-2026-12-31.md) requires the
prior advisory commit in the local object database. Use the standalone
isolated command so imports come from that snapshot. No drive is launched.

After a separate two-hop development drive is closed and its independent
physical review is finished, optionally explain its recorded decisions.
Use the original `review.json` for `two_clear` or `opening` and a fresh
output path outside the campaign. This does not run a grader, change a result
or admit a recording to the training set.

```bash
venv/bin/python -B -m tools.exit_hop_review "$COMPLETED_REVIEW" "$NEW_HOP_REPORT"
```

## B05 offline multi-lane design review

Run in an isolated checkout. Use fresh output paths. The
registration supplies the existing domain and physical scope only. No command
here registers a campaign or starts Unity.

```bash
venv/bin/python -B -m tools.multilane_exit_deck "$REGISTRATION" "$DECK"
venv/bin/python -B -m tests.exit_deck_preview "$DECK" "$BASELINE"
venv/bin/python -B -m tools.exit_event_review "$DEV_LEDGER" "$CATALOG_DIR" "$STUDY_PLAN" "$OTHER_PLAN"
venv/bin/python -B -m pytest -q tests/test_multilane_exit_deck.py tests/test_exit_event_review.py
```

The deck contains eleven prospective cases over eight connected worlds. The
no-request and feature-off controls share the opening world. The late control
moves the request to 25 m before the same decision point. Every exported
overlay keeps the request off. Lane 0 starts retain the existing laboratory's
`root_layout` rejection. Initial density and body bounds cannot certify moving
traffic or a complete gap. Preserve all existing qualification requirements.

The preview gives the existing point-mass harness a speed target equal to each
road limit and ideal lateral tracking. It keeps coordination and yield off. The
three response variants therefore share one baseline. The five 6.5 m/s
layouts stagger groups within the same 24-actor IDM registry. Check
`approach_counts` for nearby traffic throughout the moving approach and at
each preparation point. The fixed-step preview uses the heavy traffic
registry's radius and counts with the same 1 m station allowance as the
recorded grader. The original-lane tests keep requests off and feed the
synthetic actor states and IDM responses to the existing density grader.
Repeat the isolated native preview to verify traffic continuity, density
and braking responses before considering enabled tests.

Each preparation point also gets a separate 12 s constant-speed projection
of all 24 actors through the existing maneuver assessor. This deliberately
idealized assessment probes the scenario with zero forecast error. It cannot model native response, establish
model coverage, arm a drive or prove a physical exit. Never use its conditional
result as admission evidence.

The event command accepts one or more archived development study plans, their
original verdicts and receipts, and an exclusion ledger containing their exact
case and recording pairs. Use only the straight, no-request, shadow-prediction
departure studies. The reader verifies original camera and native observations,
retains repeated physics ticks and deduplicates feedback expirations by journal
identity. It writes one JSON record per drive plus a checksum index. Event rows
are inclusive. Times are original physics seconds. A sustained whole-body lane
entry requires all rotated corners inside the lane for at least one second.
An actor-center pass must move between both sides of the station error band.

`opportunities()` accepts pre-action decision sequences with explicit per-hop
evidence. An unused window requires repeated complete observations of the same
gap before a supported closure. Unknowns, changed identities, missing
confirmation, dwell, time gaps and withdrawal break continuity. Review flags
are leads for investigation. The no-request archive cannot establish a missed
route opportunity. Leave that delay unknown. Keep the independent physical
exit grader, scoring, training-label review and qualification separate.

## B05 coordinated exit inputs after the independent run

Use a separate development checkout. The input command reads the independent
worker's completed `DONE.json` and verifies its original display-on model
receipt, source identity, native tree, actor domain and road assets. The four
design results, passive previews and off controls cannot supply that receipt.

```bash
venv/bin/python -B -m tools.multilane_exit_inputs "$DECK/deck.json" "$INDEPENDENT/DONE.json" opening "$NEW_OUTPUT"
venv/bin/python -B -m pytest -q tests/test_multilane_exit_inputs.py tests/test_multilane_exit_deck.py
```

Each invocation prepares one 120 s development case. The response predictor
owns coordinated admission and the yield planner can lower speed. The separate
fixed-preference coordinator stays off. The no-request and feature-off controls
are excluded. Keep the original laboratory's lane-1 holdout contract intact.
The new lane-0 designs have a different starting position and need their own
physical evidence.

The command checks the Python runtime in a separate process. It publishes a
new overlay and the matching environment for the native player. It never
launches a drive. Bind these files to a fresh development acquisition with the
validated display, camera, storage and native player checks before driving.
Measure each adjacent lane entry from the body footprint and require fresh
gap evidence on the next hop. Check actual branch occupancy, correct refusals,
moving density, active feedback, uncertainty, comfort and whole-drive safety
independently. The no-request recorder cannot launch requested cases.

## Exit recording and timing

`tools/response_design_inputs.py` and `tools/response_independent_inputs.py` bind
`native_recording_writer=single_owner_hdf5_v1` in each new native case.
`tools/response_native_capture.py` derives the isolated writer setting from the
frozen case. It preserves full-rate images and the native receipt policy.
Legacy cases retain their original launch settings. The development player log
remains development-only. The recorder must drain its child process before
final metadata is written. Acquisition, `tools/response_holdout_qualification.py`
and `tools/response_native_observation_truth.py` check the closed counts against
the recording. Keep failed recordings and exclude them from future qualification.

Inspect `recording_provenance.segmentation_timing` in the HDF5 metadata for
selected-frame peaks in worker queue delay, mask prediction, controller wait
and lane fitting. The prediction and wait intervals can overlap. Correlate
their monotonic timestamps with `isolated_writer_timing` and the original
camera and command clocks. These diagnostics grant no drive credit.

## C31 response-aware exit world preparation

`python -m tools.response_exit_scenes` requires the checked `--base-plan`, exact
`--base-sha256`, frozen `--base-runtime`, `--template`, `--surface-specification`,
new `--output` and unique `--prefix`. It verifies the original source-bound base
registration and authors three physical opening/holding/closing worlds matching
its24actor constant-base registry, response/IDM bounds and13mps straight-root
domain. The original exit fixtures and speed limits remain unchanged.

Output is explicitly `WORLD_ASSETS_ONLY`, with no-request staging overlays and
no qualification, enabled config, acquisition or launch. Initial nearby counts
and geometry do not prove moving density, blockage, passage or a physical exit.
Use the genuine matching independent receipt and native/runtime preflight before
registering enabled exit drives. Preserve all118 original release/comparison
cells and the remaining causal/preparation families. See
[input evidence and limits](../data/reports/o4_response_exit_inputs_2026_12_22/README.md).

The prospective heavy worlds bind the original `traffic_levels.json` thresholds
and the same400m start-to-decision measurement extent. The translated root starts
at1000m, so its preparation cutoff is1400m; the legacy700m absolute coordinate
cannot be reused. Initial nearby counts include the existing1m projection bound
and require necessary all-lane stimulus. These remain input checks, not actual
moving fractions or native reaction evidence. The old registry, fixtures,
all118 release rows and numeric bars remain unchanged. See the
[density correction and model-only limits](../data/reports/o4_response_exit_density_2026_12_22/README.md).

## C31 responsive unattended launch and sleeping startup

An awake capture requires the actual console session to be unlocked. Merely
powering the display on can leave loginwindow active and rendering free-running.
The overnight worker waits on the current console user's public IORegistry lock
flag; unavailable/ambiguous state also waits. Direct capture independently checks
before creating any attempt and saves `console-session-before.json` for an
admitted awake run. It never unlocks the Mac or changes security settings.
Asleep acquisition can run with a locked session. All original render-state and
power-event gates remain. A failed original awake raw is never relabeled asleep.
See [original failed drive and diagnosis](../data/reports/o4_response_holdout_c31_2026_12_18/awake-session-admission/README.md).

`tools.response_launch_agent.build_agent` creates the complete immutable
`ProcessType=Interactive` LaunchAgent. The campaign must bind `launch_service`
with its exact `label`, installed `plist_path` and `output_root`. The executor
checks the actual installed arguments/environment and current launchd PID/class
before freezing and before each capture. Do not run the independent executor
from a background/Standard job or bypass the service check from a terminal.

For asleep captures, the original launcher receives
`--capture-display-startup-receipt /absolute/new/display-startup.json`.
`tools/response_display_bootstrap.py` finishes display wake before player launch,
waits for two advancing fresh native front frames, sleeps all online displays,
and writes original power/startup witnesses synchronously before controller and
recorder startup. The original full350 s drive follows that marker. Its original
HDF recording and first input clocks must follow the marker; startup wake history
is retained separately. No active controller frames are omitted. Missing/invalid
witnesses, capture-time wakes, remote interactions or stale camera remain failures.

Independent input `draft --case-prefix PREFIX` binds new IDs while reusing the
same world assets and all48 coverage keys. Extend the development ledger with
every inspected failed/diagnostic raw before drafting. Never silently reuse a
now-development case ID, remove the old STOP, or grant the120 s A/B/A clips any
screen-off/full-road/independent credit. See
[launch diagnosis](../data/reports/o4_response_holdout_c31_2026_12_18/unattended-launch-profile/README.md).

When macOS omits the per-session lock marker after unlock, admit only an explicit
boolean Root IOConsoleLocked bound to the unique current on-console UID with
a completed login. Missing/malformed state still waits, and either true lock
marker denies awake capture, including screen-saver grace states. Never infer
unlocked from absence alone. A changed parser requires its checked source and
prospectively registered acquisition; retain the old idle-job interruption.

## C31 independent input freeze and persistent overnight acquisition

The public original capture CLI requires `--case-id`. The overnight executor uses
`capture_command` and a regression test runs the actual original argument parser,
stopping before acquisition. The original sourceec88 job used `--cell-id` and
retains its argument-parser exit2/STOP with no capture or independent credit.
Corrected source requires its own code readiness and new acquisition freeze; never
rewrite or silently restart the original frozen campaign.

`python -m tools.response_independent_inputs draft` requires a new output, the
original world manifest, native preflight and nominal feasibility receipts, base
plan, native directory, checkpoint and fresh exclusion ledger. Source must be
committed and clean. Output is a rejected draft with all48 actual case/permission/
overlay chains; generation grants no qualification. `freeze` additionally requires
actual original complete Mac readiness and exact-head terminal CI. It validates
all original independent/collection/execution contracts and192GiB output budget
plus15GiB live floors before publishing usable registration bytes.

`python -m tools.response_mac_readiness --head HEAD --output NEW` runs complete
Python, isolated timing and scoring/comfort/golden groups on the actual Mac,
retaining process/log evidence. It does not launch driving or substitute Linux CI.

`python -m tools.response_overnight run --campaign PATH --campaign-sha256 SHA`
is the local LaunchAgent entrypoint, not a reminder. Its immutable campaign binds
the committed checkout, draft, actual Mac checks and explicit SSD/control outputs.
It waits for the original exact-head CI and verifies complete logs and the actual
tested full Git tree, then freezes the inputs. Captures run20:00–08:00 New York,
reserving full capture and grading time outside01:30–05:30. The existing nightly
job lock is shared and never cleared/displaced. Each actual drive is immediately
graded through the original grader. A failure, unexplained interruption, source
change or unacknowledged original attempt writes STOP.json and ends the worker;
there is no unchanged automatic driving retry. Passing original bindings are
rechecked on resume. Existing scheduled jobs are unchanged. Pending work survives
the morning cutoff and continues the next evening. Final original48-case grading
and receiver verification are required before a model receipt; B05 remains open.

`tools.response_native_input_probe` is isolated non-driving Unity input/pure
mechanism evidence. `tools.response_independent_feasibility` is nominal component
opportunity evidence; neither supplies camera/actual maneuver or driving credit.
See [preflight evidence](../data/reports/o4_response_holdout_c31_2026_12_18/independent-acquisition-preflight/README.md).

## C31 prospective independent world assets

The eight targeted awake/asleep drives and publicationCI364 pass. The earlier
pending-drive notes below are retained history. Independent36+12 acquisition
and B05 release remain open.

`python -m tools.response_independent_scenes` authors candidate world assets for
all48 original coverage keys, sharing24 physical worlds between display regimes.
It requires `--base-plan`, its exact `--base-sha256`, `--base-runtime` pointing
to the original frozen runtime, `--template`, `--surface-specification`, a new
`--output` directory and a unique `--prefix`. The original design registration
and all source pins are checked before its domain is reused. Prospective IDs
must be disjoint from the original development ledger and design IDs.

Run from committed authoring source after its relevant checks. The source,
template, surface specification, world files and exported assets are hashed.
All24 actors retain constant-base9 IDM preferences and source-bound response
rules. Coupled scenes use the existing12→6.5m/s spatial posted-limit path,
ordinary following and zero holding offset. Root length retains the complete
350s drive plus12s future and original body/error/speed caps.

Output `world-assets.json` explicitly says `WORLD_ASSETS_ONLY`. This command
does not assemble validation permissions, register/freeze acquisition, schedule
a job, launch Unity, read recorded futures or issue qualification. Preserve
rejected or partial output without capture credit. Before any independent
drive, complete every case/permission chain, actual native/source/maneuver
feasibility, updated development exclusions, full readiness/storage admission
and a persistent verified overnight job outside01:30–05:30New York. Full original
grading and all coverage keys remain mandatory. See
[world preparation](../data/reports/o4_response_holdout_c31_2026_12_18/independent-world-preparation/README.md).

**C31 OFF native-startup audit (2026-12-20):** Frozen70e passes9596Mac/four timing plus existingXPASS/83goldens/native275/CI362 and three fresh awake positives (159,135future comparisons/zero violations). Its OFF drive physically passes99.9498998%camera/all5sigma100 but the source auditor expectsbase9on8actualpre-profilezero rows; originalNOT_MET and4asleepunrun remain. The audit now binds exact camera clock/observation text to already verified native initialization flags; absence, registry/capability/source/physical gates remain. All197affected checks pass, including32new native/receipt/provenance negatives; originalraw/grades unchanged. Actual source-only diagnostic passesall8019rows. FullanalysisMac/CI and explicit separately bound revalidation/resume remain pending. Runtime/model/native sources stay exactly70e; preserve validawakecaptures. Independent48/B05open. [Evidence](../data/reports/o4_response_holdout_c31_2026_12_18/off-native-startup/README.md).

**C31 sensor-only active receipt work (2026-12-20):** Source746 passes9575Mac/four isolated timing plus existingXPASS/83goldens/native275/exact-sourceCI361. Its first fresh recovery retains source/physical/quality/mechanism PASS and46,881future comparisons/zero violations, but one real camera heading-allocation outage excludes two primary-recovery future points; original NOT_MET/sevenunrun remain. The candidate advances unchanged already-witnessed active timers from the real bound scalar/native receipts on explicitly sensor-only callbacks, avoiding another lateral snapshot. New/changed/releasing episodes retain full-camera processing; fresh qualified camera data still gates forecasts and admission. All312affected checks pass, including21new cases. Genuine-estimator paired component work falls4.574024to0.130522ms/receipt with exact three-hypothesis timer parity; whole-drive improvement is unproven. Full current Mac/CI/new8 remain pending; independent48 and B05 stay open. [Evidence](../data/reports/o4_response_holdout_c31_2026_12_18/active-receipt-camera-work/README.md).

**C31 real joint-expiry continuation (2026-12-20):** Source3bc passes9566Mac/4timing plus existingXPASS/83goldens/exact-sourceCI360. Its first fresh recovery remains NOT_MET: physical return/source/qualityPASS43,832future comparisons/zero violations, but expiry drops response receipts and loses later recovery/phase4 coverage. The real joint observer has no pose or control deadline after expiry; the passive adapter now permits that explicit absence while retaining same-body/causal clocks, the real scalar source, witnessed unchanged active hypotheses and all original source-gap rules. It fabricates no deadline/lateral state and still requires fresh qualified camera data for forecasts/admission. All320affected contracts pass, including real stationary/moving expiry and strict status negatives. Full corrected Mac/CI/new8pending; independent48/B05open. [Evidence](../data/reports/o4_response_holdout_c31_2026_12_18/expired-joint-response-continuation/README.md).


**C31 no-request root command correction (2026-12-20):** Source43 passes Mac9549/timing4 plus existing XPASS/83goldens/native275/exact-sourceCI359. Three fresh awake positive cases pass158,961future comparisons with zero envelope violations, including departure late-phase coverage and coupled camera availability. The fourth control remains NOT_MET: diagnostic exit-connection metadata triggers8,952native no-request lock rejections, preventing drive start. The candidate keeps diagnostic provenance but marshals an empty connection command only for an inactive no-request root; native locks, control values and gates are unchanged. All277affected checks pass, including17new routing/negative contracts. Corrected full Mac/CI and a new eight-case awake/asleep set remain pending. Independent48/B05 remain open. [Evidence](../data/reports/o4_response_holdout_c31_2026_12_18/off-control-root-command/README.md).


**C31 continuity lifecycle correction (2026-12-20):** The first continuity candidate5b7b2f13 passes9544Mac/4timing plus existing XPASS/83goldens, but five added startup/inactive/indication-change regressions fail before any capture. The producer now attempts passive continuation only for a witnessed active episode and unchanged accepted indication; other unavailable callbacks leave history untouched for the original fresh-camera rules. All405 affected checks pass; genuine gaps/contradictions/unobserved activations still fail. Original failure outputs/source are retained. Corrected full Mac/CI and eight new awake/asleep designs remain pending; native evidence requires exact reuse verification. Independent48 and B05 remain open. [Evidence](../data/reports/o4_response_holdout_c31_2026_12_18/active-response-continuity/startup-lifecycle/README.md).

**C31 active response continuity (2026-12-19):** Source e5bcd050 passes Mac9492/timing4 plus existing XPASS/83goldens/native275/exact-source CI357. Fresh recovery passes47,134 future comparisons/zero violations; departure remains NOT_MET solely missing late forecast roles/phase4 despite physical/source/prediction PASS43,352/zero and99.817375%camera availability. One camera-unavailable row drops live response inputs and latches the original source-gap rejection; all original native data remains. A separately typed, non-authoritative scalar/native continuation now preserves only already witnessed active response timers, with all three hypotheses, unchanged accepted indication and original0.2s measured-source bound. It cannot supply lateral state, infer activation or produce forecast seeds until fresh qualified camera data returns. All400 affected contracts pass, including exact original timing, cancellation, source negatives and the actual stall pattern. Original failed raw/grades remain unchanged; full current Mac/CI and eight fresh awake/asleep designs are pending. Independent48/B05 remain open. [Evidence and limits](../data/reports/o4_response_holdout_c31_2026_12_18/active-response-continuity/README.md).

**C31 camera-command delivery (2026-12-19):** Source df4 passes Mac9455/timing4 plus existing XPASS/83goldens, unchanged native275 and exact-head CI356. Fresh recovery and departure pass; coupled keep-lane remains NOT_MET solely at98.955159% native camera availability, with source/prediction/mechanism PASS and62,160 future comparisons/zero violations. Five cases are unrun. All raw/failures/frozen inputs remain preserved. The candidate batches original own/response history with the initial vehicle read, reuses that exact response once within its camera cycle and retains strict source checks, fallback and the late refresh. Bounded immutable clock-text parsing also preserves exact receipt values. All254 affected contracts pass; actual camera commands are identical with one fewer HTTP read, and pure history parsing improves90.10% in a source-equivalent component benchmark. Full current Mac/CI and new eight awake/asleep designs remain pending; unchanged native evidence requires exact inventory verification. Independent48 and full B05 remain open. [Evidence and limits](../data/reports/o4_response_holdout_c31_2026_12_18/camera-command-delivery/README.md).


## C31 first-applied role/source development audit

`av_stack/activation_experiment.py` supplies an optional development-only initial-role signal child of the original departure manifest. Configure the hash-bound `activation_experiment_path`/`activation_experiment_sha256` pair only in shadow mode with that sole departure parent. The strict manifest binds case, parent, world/surface/domain, common production/native source, initial integer role and source-selected activation window. It delays/cancels the signal; original lateral/speed/clearance/recovery ownership remains. Every candidate is tied to the original feedback source/deadline, and the forecast program begins at actual native first application.

`tools/response_activation_validation.py` exposes read-only `assess_activation(f, manifest, manifest_sha256, parent, parent_sha256, domain)` and `audit_activation_sources(f)`. They rederive signed role/range intervals from original source fields, bind the first actual command receive/copy/physics event, and compare the recorded same-body source with recorder precision/padding. Missing original body epochs are refused. The `response_activation_source` invariant lint routes the same source agreement check. These APIs read JSON/HDF primitives, launch no Unity and load no archived controller snapshots. The response prediction analyzer binds the same verified receipt, case hash and actual first-application program before grading futures. Independent registrations additionally pin this reader and bind the child's requested role to its coverage key.

The complete collector must still establish earliest eligible source selection and all whole-drive gates before issuing qualification. [Checkpoint evidence](../data/reports/o4_response_holdout_c31_2026_12_18/activation-source/README.md).

## C31 qualified native response boundary

For opt-in enabled response prediction, set both `qualification_path` and `qualification_sha256` under `behavior.route_intent.response_prediction`. Pass the same file/hash to the private native player using `AV_RESPONSE_QUALIFICATION` and `AV_RESPONSE_QUALIFICATION_SHA256`. Missing/mismatched/legacy receipts or an unsupported loaded world fail closed. This is mutually exclusive with native development-departure permission. No receipt is produced by the runtime; a genuine independent collector must establish it first.

`behavior.response_evidence.verify_qualification` reads the v2 frozen registration and every registered required/extra case under the original error policy. The existing v1 analysis reader stays distinct from driving permission. The v2 native scope binds loaded source stamp, clock, body/speed enclosures and complete actor/IDM registry. `behavior.response_native_qualification.NativeQualification` checks the current native receipt before the original response-union admission. Both command writers and the async recorder carry the same exact qualification/path provenance. Native retention begins only on actual same-command physics application before its original deadline; reception alone supplies no owner. Complete physical/source grading, private build/probe, actual-role activation, source-frozen independent acquisition and full B05 qualification remain pending. [Implementation evidence](../data/reports/o4_response_holdout_c31_2026_12_18/native-gate/README.md).


## C31 registered independent response analysis

`tools.response_holdout_registration.load_registration(path, expected_sha256)` validates a complete prospectively pinned `driver_response_holdout_registration_v1` before any future motion is read. Supply the frozen original policy, all36 required mode/initial-episode-role/trajectory/display keys, every registered extra cell, development case/recording exclusions, exact per-case model/permission/world/domain sources, native operating-probe inputs and source pins. Experimental permission manifests remain in their development-only scope; dataset partition does not grant model authority. The operating probe is source-bound input evidence, not native build or whole-drive qualification.

For independent data, call `tools.response_prediction_validation.analyze(recording, output, case_path, case_sha256=..., registration_path=..., registration_sha256=...)`. The output directory must be new. The analyzer checks the original recorded acquisition timestamp and duration target, actual permission paths/hashes and every producer context. It then applies the existing source/physical-return and original error gates. A bare independent label, foreign producer, reused development recording or missing coverage is rejected. Development cases keep their original API and cannot consume an independent registration. These read-only APIs launch no simulator and load no archived controller snapshots.

For **offline scorer revalidation only**, the same API accepts `registration_source_root=ABS_FROZEN_REPO`: verify all original registration source pins and the producer identity against that intact checkout while running the corrected reader in a separate checkout. This adds `offline_revalidation` metadata and never issues qualification. It does not rewrite a registration or bypass the whole-campaign collector's frozen executable/grader closure. Preserve original NOT_MET reports and use a new output directory. `tools/coordinated_prediction_validation.py` now uses the complete initial contiguous collinear straight chart, including speed-only segment splits, for both camera-aligned body positions and original native receipt positions. Curvature, road eligibility, geometric discontinuities and original future-error/phase gates remain. See [C32 scorer correction](plans/c32-collinear-truth-chart-2026-12-28.md).

For the bounded C32 scorer continuation, `python -m tools.response_grader_continuation --contract ABS_JSON --contract-sha256 SHA` checks the intact original C32 producer/registration/acquisition, complete executable and native equivalence, exact current grader source, original Mac/CI evidence, three retained raw/receipt/grade bindings and all 21 remaining case IDs. It changes no pins or outputs and launches no simulator. Adding `--case-id ID --output NEW_DIR` runs every original physical/source/operating/mechanism/prediction gate with the corrected grader, retaining the original grade. The collector accepts the same contract through `--continuation-path ABS_JSON --continuation-sha256 SHA`; it still regrades all 24 unique whole drives and verifies the unchanged runtime receiver before issuing qualification, with the continuation contract bound in the receipt. Original acquisition continues in the original frozen producer checkout. See [the continuation plan](plans/c32-grader-continuation-2026-12-28.md). Default calls retain their original same-checkout behavior.

C33 keeps the pre-maneuver road horizon in `road_curvature_horizon_signed` / `road_curvature_horizon_distances` while `apply_to_reference` adds the active lane-change/return curvature to the steering horizon. The map-based regime handoff reads the validated road snapshot; actuator feedforward retains the combined reference. Idle paths clear the owned snapshot, and malformed/missing snapshots retain the existing conservative preview/fallback. No controller threshold, return gate, legacy preview mode or speed limit changes. [Plan and retained native failure](plans/c33-road-and-maneuver-curvature-2026-12-29.md).

The common production identity removes only the five explicit permission hashes; actual case identities are retained separately. No qualification receipt is emitted. Complete acquisition/freeze/receipt, native monitoring, physical/camera/uncertainty/comfort/scoring, error and collector gates remain mandatory before the model can be admitted. Current implementation and limits: [C31 registration checkpoint](../data/reports/o4_response_holdout_c31_2026_12_18/registration/README.md).

## C26 actual-command signal-only development

`tools.response_prediction_validation.analyze` additionally binds a signal-only case's `signal_experiment_sha256` and `signal_program` to the runtime's hashed manifest and every projected forecast. Supply the actual accepted-command origin. Missing,mismatched,changed or unregistered programs are rejected; all three raw branches and every eligible future error remain retained. The program is a known future own-intention policy,not a native traffic script. This API remains read-only and loads no archived controller snapshots. C25 native-probe cases without a program retain their original validation path. Signal-only development results do not qualify ordinary departures,returns or yield-on speed preparation.


Single source of truth for what each top-level script does, when to use it, and whether it launches Unity.

Response prediction development uses `behavior.route_intent.response_prediction` with explicit `mode: shadow`, a SHA-bound static simulation domain and legacy `coordination_mode: off`. It does not read native actor preference, response mode/phase or future scripts. All opening/holding/closing branches remain in immutable background artifacts; ordinary and mandatory new departures remain blocked without independent response qualification. The native response-traffic departure prohibition is still present. The default configuration is unchanged.

`tools.response_prediction_validation.analyze(recording, output, case_path, case_sha256=...)` is a read-only Python API and launches no Unity. Supply a new output directory and the prospectively hashed `driver_response_validation_case_v1` file. It verifies the bound track/domain and native world audit, then projects the same predeclared truth branch for every future point after original artifact-hash checks. Every conditional branch stays in the original JSON. It writes the original report/errors plus `response-assessment.json` using the unchanged C23 envelope; it cannot pick a best future fit or grant admission. Native-probe development is distinct from accepted-command holdout evidence. No archived controller pickle is loaded.


`tools/lane_change_analysis.py` reads `control/lane_change_target_lane_index` for the logical planner destination in decision events and committed-path replay. `control/target_lane_index` remains the exact target published with the command; it can still name the origin lane when a decision completes after that send. Native transport checks and command-based windows keep this sent target. Historical files without the new field use their original target interpretation; legacy ControlCommand writers default the new field to the sent target. No future-frame destination inference, path/reference tolerance or qualifying gate changes. Original C10 failed records stay failed. This is read-only analysis and launches no Unity.

`python tools/build_actor_motion_kernel.py` explicitly builds the optional exact scalar actor-update/endpoint-validation kernel on macOS or Linux, using the system C compiler and current Python headers. It launches no Unity, camera capture or driving process and installs no dependencies. The runtime never builds it implicitly. Flags disable fast math, contraction and builtin pow/sqrt replacement. The local ignored extension and JSON build manifest must match source, loader, binary and flags before loading. The bounded-model identity binds this backend separately from its existing source set, preserving read-only historical receipt support. Missing extension uses the unchanged Python reference; an enabled compiled qualification cannot be reused for a different backend identity. CI builds it explicitly and requires its exact-parity/safety tests. Freeze the build/manifest with all other inputs before native qualification, and never rebuild during capture.

Exit coordination model development uses an explicit behavior.route_intent.coordination_mode: shadow overlay with yield_behind enabled. Off is the default; active admission is not implemented by this mode. The adapter freezes current production longitudinal/ACC/radar/speed/yield owners, previous sent-command history and supported IDM actors before control. A bounded background process calculates forecasts sampled at the existing confirmation period and execution-state changes. Sampling grants no command/admission authority. Counterfactual commit-now, executed keep/yield and executed commit/continuation have distinct roles; unavailable inputs/errors stay visible.

Preserve each DRIVE.coordination directory beside its DRIVE.h5. It contains immutable input snapshots and complete forecast JSON artifacts; small HDF references carry their hashes, original recording/native frame and completion epoch. Historical completion cannot become a current admission result. The analyzer checks the artifacts and grades at the original source row; keep forecasts are censored at a later observed lane-change transition. The failed synchronous second development candidate is retained and receives no physical/calibration credit; background acquisition still needs its own prospective physical/source checks.

Use python tools/analyze/analyze_coordinated_prediction.py DRIVE.h5 --output NEW_DIRECTORY to compare executed shadow forecasts against later direct native body station/speed and complete simulated actor observations. Counterfactual paths are counted but never scored as an execution that did not occur. Original body times/identities are preserved, model-domain exits/missing future observations are counted separately, and correlated forecast/horizon samples are not independent trials. Output report.json/errors.json are model-development statistics, not admission qualification. The CLI launches no simulator and hashes its source recording before/after reading. Sources and expected cells must be frozen before any native acquisition using the existing private-player/backup protocol.

`python tools/analyze/qualify_exit_motion.py FROZEN_PLAN.json --output NEW_DIRECTORY` uses `tools/coordination_qualification.py` to compare a prospectively fixed future-error policy with independent whole native holdouts. It requires unchanged source/configuration pins, the complete registered cell set, awake/asleep coverage, original recording hashes, physical/source passes, command parity and executed motion phases. Development recordings cannot be reused as holdouts. Every recorded future sample must fit its declared envelope; an unmeasured or failed case cannot pass. This qualifies the bounded model only; opt-in coordinated driving and full release remain separate. The CLI never launches a simulator or changes its plan/recordings. `tools/coordination_replay.py` independently checks native source identity, actual first-control parity, production geometry and common-timeline timing from hash-bound JSON sidecars when grading a coordinated commit. It never unpickles recording artifacts. `off` remains the default; `enabled` requires an exact-source independent model receipt at startup, and unsupported new admission domains retain the existing live owner.

If you are unsure which command to run, start here first.

## Quick Intent Map

- Run full AV stack (perception -> trajectory -> control): `./start_av_stack.sh`
- Run GT drive on a specific track (launch Unity player + GT follower): `./start_ground_truth.sh --track-yaml tracks/s_loop.yml`
- Run GT follower only (bridge + follower, Unity already running): `./start_ground_truth_follower.sh`
- Offline trajectory-lock replay (no Unity needed): `python tools/analyze/replay_trajectory_locked.py ...`
- Offline control-lock replay (no Unity needed): `python tools/analyze/replay_control_locked.py ...`
- Stage-4 latency/noise suite (offline): `python tools/analyze/run_latency_noise_suite.py ...`
- Stage-5 counterfactual layer swap (offline): `python tools/analyze/counterfactual_layer_swap.py ...`

## Startup Scripts

### `start_av_stack.sh`

- **Purpose:** Start bridge + AV stack with optional Unity launch/build flags.
- **Unity launch behavior:** Does not launch Unity unless you pass `--launch-unity` or `--run-unity-player`.
- **Perception default:** Refined segmentation0f248...; `--segmentation-checkpoint data/segmentation_dataset/checkpoints/segnet_legacy_5ff60c6f.pt` selects April rollback; `--use-cv` selects CV.
- **Use when:** You want closed-loop AV behavior through your current stack.
- **Scenario overlay (2026-11-15, T-ACC-SCENARIO-OVERLAY-DROP):** a scenario YAML names its config overlay in a `# config: config/<overlay>.yaml`
  header line (all 18 `tracks/scenarios/*.yml`); when `--track-yaml` points at such a file and no `--config` is passed, the script appends
  `--config <overlay>` and prints `Scenario config: …`. An explicit `--config` wins (A/B arms); `AV_SCENARIO_CONFIG_AUTO=0` disables it; a header
  naming a missing file exits 1. Before this the mapping lived only in the gitignored `.claude/docs/scenario_registry.md` and the 11-14 nightly
  launched G1 / G2 / H6 on the base ACC block. Lint `scenario_config_overlay` FAILs a recording that ran without it. Test: `tests/test_scenario_config_overlay.py`.
- **Free-space guard (2026-11-25, T-RECORDINGS-POOL-NO-SIZE-BOUND):** refuses to launch — exit **3**, before the bridge, the venv and Unity — when the
  volume the run records to (`--recording_dir`, default `data/recordings`) has under `--min-free-gb` GB free (default 15, or `AV_MIN_FREE_GB`; `0` = off).
  A batch tool that launches with `check=True` therefore stops at the first refused trial instead of filling the disk. A full-rate 60 s run is ~1 GB.
- **Camera stride (2026-11-25):** `--camera-stride N` exports `AV_RECORD_CAMERA_STRIDE` (1 camera image in N kept; the stack sees every frame — storage
  only). Without the option the environment variable is used as before, and a single run is full rate. **Any loop of runs passes `--camera-stride 22`**
  (45 MB instead of ~1 GB per run); omit it only for a run you will replay — `replay_perception*.py`, `replay_control_locked.py` and
  `counterfactual_layer_swap.py` refuse strided recordings. Test: `tests/test_launcher_disk_guard.py` (runs the launcher against a floor no disk meets).

### `start_ground_truth.sh`

- **Purpose:** One-command GT drive run using Unity player + ground truth follower.
- **Unity launch behavior:** Launches Unity player.
- **Track selection:** Yes (`--track-yaml tracks/s_loop.yml`, `tracks/oval.yml`, etc.).
- **Perception default:** Segmentation by default; override with `--use-cv`.
- **GT lane semantics default:** `--gt-centerline-as-left-lane=true` (single-lane semantics; expected GT width ~= half road width on `s_loop`).
- **Strict GT options:** `--strict-gt-pose` (zero manual controls) and `--strict-gt-feedback` (fail on GT feedback integrity gaps).
- **Fast record option:** `--fast-record` (GT-only fast path that skips full stack compute and records camera + vehicle + GT control).
- **State-lag experiment:** `--gt-record-state-lag-frames=N` (fast-record only) offsets recorded vehicle state by N frames for camera/state phase-alignment A/B tests.
- **JPEG load experiment:** `--gt-jpeg-quality=Q` (10-100) lowers camera encoding cost for reversible capture-pipeline A/B tests.
- **Upload worker default:** `--gt-camera-send-async=true` queues camera uploads through one worker coroutine by default to reduce capture/send jitter in GT recordings.
- **GT rotation source experiment:** `--gt-rotation-from-road-frame=true` uses closest road-frame tangent for GT rotation/velocity direction (reversible A/B for heading bias checks).
- **GT sync capture default:** `--gt-sync-capture=true` (capture on physics ticks with deterministic timestamps for GT recordings).
- **GT fixed timestep override:** `--gt-sync-fixed-delta=0.033333333` (GT sync runs force `Time.fixedDeltaTime` to ~30 Hz unless overridden).
- **Top-down experiment switch:** `--gt-disable-topdown=true` disables top-down capture for reversible A/B throughput testing.
- **Projection diagnostics default:** Unity now emits right-lane fiducials (vehicle-frame + Unity `WorldToScreenPoint` pixels) for front-camera projection validation in GT runs.
- **Cadence behavior:** GT follower loop is deadline-paced (~30 Hz target) and skips duplicate camera timestamps to reduce frame-time jitter in recordings.
- **Runtime logging default:** `--log-level=error` (benchmark-safe default). Use `--diagnostic-logging` or `--log-level=debug` only for diagnosis runs.
- **Stream sync policy default:** `--stream-sync-policy=aligned`. For replay-oriented throughput captures with full stack active, prefer `--stream-sync-policy=latest`.
- **Use when:** You want a clean GT-drive recording on a chosen track.

### `start_ground_truth_follower.sh`

- **Purpose:** Start bridge + `tools/ground_truth_follower.py` only.
- **Unity launch behavior:** Does not launch Unity.
- **Track selection:** No direct track flag (track comes from already-running Unity instance).
- **Use when:** Unity is already running and you only need GT follower app startup.

### `tools/promote_golden_gt.sh`

- **Purpose:** Promote a recording to canonical golden GT naming for replay baselines.
- **Default behavior:** Copies source file into `data/recordings/` using `golden_gt_<date>_<track>_<sync-policy>_<duration>.h5`.
- **Safety default:** Non-destructive (`--mode copy`), with optional `--mode move`.
- **Overwrite behavior:** Requires `--force` to replace existing destination.
- **Use when:** You want to refresh or add officially tagged golden GT files without manual renaming.

### `launch_unity.sh`

- **Purpose:** Unity launch helper.
- **Use when:** You want manual Unity launch flow separate from AV/GT script wrappers.

### `build_unity_player.sh`

- **Purpose:** Build the macOS Unity player (`unity/AVSimulation/mybuild.app`) via
  `BuildPlayerCLI.BuildMacPlayer` in batchmode. Invoked automatically by
  `start_av_stack.sh`; rarely run by hand.
- **Unity launch behavior:** Runs Unity in `-batchmode -nographics -quit`. **Requires an
  activated Unity Editor licence** — builds fail with exit 198 and
  `"No valid Unity Editor license found"` if the licence has lapsed. Running an
  already-built player does not need a licence.
- **`--skip-if-clean`:** Skips the build when `mybuild.app.stamp` records the tree hash of
  the Unity project **as it is on disk** (`Assets`, `Packages`, `ProjectSettings`;
  uncommitted and untracked non-ignored files included — on a clean tree this equals
  `HEAD:unity/AVSimulation`). The stamp is written automatically after each successful build.
  - Until 2026-11-17 the stamp was the HEAD hash and a dirty tree never skipped. Two
    consequences: a player built from uncommitted C# was stamped as HEAD's (revert the C#
    and the stale player would have been accepted), and uncommitted C# forced a build on
    every launch — on 2026-11-17 the licence had lapsed, so the nightly pre-flight recorded
    nothing (`dt_p95: 9999ms`) and both sweeps ran with `AV_NIGHTLY_NO_FRESH_E2E=1`.
  - Do **not** reintroduce an mtime comparison here: the Unity build rewrites
    `ProjectSettings/*.asset`, so source mtimes are always ≥ the build output and a
    timestamp check can never pass. A prior version also stat'd the `.app` *directory*,
    whose mtime tracks only its immediate entries and read 2026-04-16 while the actual
    build was 2026-05-06. Between the two, `--skip-if-clean` never fired and every run
    was forced into a build — which, with the licence lapsed, meant no runs at all.
  - **Seeding an existing player:** if you have a known-good player but no stamp, and the
    Unity tree is clean, run
    `git rev-parse "HEAD:unity/AVSimulation" > unity/AVSimulation/mybuild.app.stamp`.
    On a dirty tree, seed only after showing no source file changed since the last
    successful build (the stamp's own mtime); the hash to write is the one the
    "does not match" line prints in full via `unity_tree_hash`. The stamp is gitignored.
- **Use when:** Unity C# / Assets / ProjectSettings changed and you need a fresh player.

### `stop_av_stack.sh`

- **Purpose:** Stop running AV stack processes.

## Scheduled / Automation Scripts

### `tools/nightly/notify.py`

- **Purpose:** Sends the nightly job email over duckAgent's Gmail SMTP credentials. Since 2026-09-25 it has a report mode: `--job <nightly|sweep|acc-sweep|process-health> --log <path>` renders the job's `data/reports/*` file into a professional HTML email (GATE badge, KPI chips, **Next steps first**, coloured results table, "Changes vs last night", one card per failure with Root cause / Action, raw report + log tail as appendix) with a plain-text alternative. Without `--job` it is the legacy plain-text body-on-stdin mailer. `--preview out.html` renders without sending; `--to` overrides the recipient.
- **Use when:** Called from every wrapper's `notify_on_exit` trap. Manual: `tail -n 100 log | python3 tools/nightly/notify.py "subject" --job acc-sweep --log log --preview /tmp/x.html`.
- **Failure mode:** rendering is wrapped so a parse bug degrades to the legacy body, never to a missing email.
- **`--stale-report REASON` (2026-11-22):** the wrapper's word on whether THIS run wrote the report. A reason (`USAGE LIMIT`, `BUDGET EXCEEDED`, `TIMED OUT`, `NOT RUN`, …) replaces the GATE badge and attaches the file on disk as "Previous report — NOT this run's"; an empty string means the wrapper vouches for the report; omitted, a report whose header names only other dates is marked `REPORT DATED <d>`. `--preview` returns before any credential is read.

### `tools/nightly/report_render.py`

- **Purpose:** Parsers + HTML/text renderer behind `notify.py --job`. One parser per job, keyed on the structures the PROMPTs contract: the canonical `GATE:` line, the results table rows, the `Changes from Night-N:` block, and per-failure blocks with `Root cause:` / `Action:` lines (acc-sweep); table + `Next action:` / `Do NOT tune` lines (sweep); the `[FIXED]/[FLAKY]/[REAL_BREAK]` items (nightly); headings of the newest `process_health_*.md`. Any parse failure is reported inside the email and falls back to the raw report.
- **Use when:** `python3 tools/nightly/report_render.py acc-sweep --preview /tmp/acc.html --log <log>` to preview the email for the current report. **If you change a report's layout in a PROMPT, change the parser here in the same commit** — the email's "Next steps" section is only as good as the `Action:` lines the agent writes.
- **Tests:** `tests/test_nightly_report_render.py` (`TestStaleReport` pins the three `stale_reason` states; `TestCorridorRows` pins the `C` ids, `TestCorridorAbortAndStopRows` the C4 / C5 rows, `TestCorridorSteadyFollowRow` the C6 row).
- **Row ids (2026-11-27):** the acc-sweep parser accepts ids in `[ACGHL]` — `C1`–`C6` are the corridor scenarios (C4 / C5 since 2026-11-29, C6 since 2026-11-30). A row or card whose id letter is outside the class is DROPPED from the mail while the report's own `total=` still counts it: a new scenario family adds its letter here in the commit that adds the scenarios.

### `tools/nightly/run_guards.sh`

- **Purpose:** The run guards shared by the four launchd wrappers (2026-11-22). SOURCED, never executed: the wrapper sets `LOG REPORT RUNTIME DATE CLAUDE_TIMEOUT JOB_NAME`, defines `run_job()` and calls `run_job_guarded` then `check_run_did_work`. It owns the exit classes and the failure half of every email subject — **2** exit 0 but the report was not written, **3** not logged in, **4** the account's usage limit ended the run, **5** `--max-budget-usd` ended it, **6** another nightly job held the run lock for 2 h (nothing was run).
- **Why:** on 2026-11-22 the acc-sweep died at 04:18 on `You've hit your session limit · resets 6:10am` (an interactive session at 01:10 had opened the usage window the 02:00–05:00 jobs share), exited 1 and still mailed `gate=PASS`: the subject and the HTML badge both read the previous night's report. Rule: **a result is quoted only from a report this run wrote** (`report_written_tonight`); otherwise the subject is the cause plus `report NOT written`, with the heartbeat counts labelled `NOT a gate`.
- **Usage-limit retry:** one retry, only when the limit line carries a clock time, the reset is ≤ `LIMIT_RETRY_MAX_WAIT_S` (4 h) away and the retry would start before `LIMIT_RETRY_LATEST_START` (08:00). A weekly / day-named limit, a second limit, or a wake more than 15 min late is not retried. The subject says `[2nd attempt, after a usage-limit reset]`. An evening manual run never retries by design.
- **Run lock:** `$RUNTIME/locks/nightly_job.lock` is held only inside `run_job` (not during the retry wait), so a retried job cannot overlap the next wrapper's Unity run. A dead holder's lock is cleared; a live one is waited on for `JOB_LOCK_MAX_WAIT_S` (2 h), then exit 6 / `NOT RUN`.
- **Reading a failure line:** only at line start and only in the LAST attempt's log — an agent quoting `Exceeded USD budget` in its report does not classify the run.
- **Use when:** never by hand. To change a subject or an exit class, change it here, not in a wrapper. Every tunable is an env override (`LIMIT_RETRY_*`, `JOB_LOCK_*`); `guard_now` / `guard_sleep` are the only clock accessors, which is what lets the tests step time.
- **Tests:** `tests/test_nightly_run_guards.py` — sources the library in a sandbox with a file-backed clock, replays the 11-22 acc-sweep and process-health logs, and runs each wrapper's real `compose_subject`. Not covered: the nightly, sweep and acc-sweep wrappers as whole scripts (acc-sweep's pre-flight launches Unity).

### `tools/analyze/segmentation_decoder_replay.py` (2026-12-03, T-PERC-LANE-ASSIGNMENT / T-PERC-SINGLE-LINE-FALLBACK)
- **Purpose:** the ego-lane decoder's offline oracle — run the production segmentation model on a recording's REAL camera frames, decode the same mask with each
  `perception.lane_assignment` rule, convert the lines as the orchestrator does (camera-model row of the road point D ahead, ground-truth lookahead depth, no
  distance scaling), emulate both `single_line_completion` rules on one-line frames, and compare the full-pipeline pair with the ground-truth lines — per rule
  combination and per selected lane.
- **Run:** `python3 tools/analyze/segmentation_decoder_replay.py <rec.h5> [--max-frames N] [--json out.json]` (no Unity; MPS). The camera row IS the vehicle row —
  `camera/frame_ids` is Unity's frame counter, never an index.
- **Read:** "full pipeline … centre / width error vs GT" — a rule ready for a Unity A/B pairs the ego lane on multi-lane recordings (centre within ≈ 0.05 m) and
  reproduces the legacy pair on single-lane ones to the centimetre. Reference run 2026-12-03: three-lane straight +3.11 → −0.01 m; L2 +3.17 → −0.01; C1 left lane no
  longer paired with the road edge; s_loop / hill / highway_65 identical.

### `tools/analyze/lookahead_row_replay.py`

- **Purpose:** Offline oracle for `perception.lookahead_row_source` (T-PERC-LANE-WIDTH-ON-GRADE, 2026-11-21): re-evaluates a recording's lane polynomials at the camera-model row (`perception/lookahead_row.py`) instead of the row the stack used, and prints perceived − GT width (median, std, variance, % > 1 m) both ways. Exact without the converter: width scales with the pixel gap between the two fitted lines at the row.
- **Use when:** `python3 tools/analyze/lookahead_row_replay.py <rec.h5> [...] [--json]` — before any perception-width verdict on a graded or rolling track, and to check a recording made under `unity_reported` (the row it replays as "recorded" is that source's). Lint `lookahead_row_vs_camera_model` says which source a recording consumed.

### `tools/nightly/run.sh`

- **Purpose:** Wrapper invoked by launchd at 2am local time to run the nightly test-fix agent. Pulls `main`, runs the suite itself (`tools/nightly/run_suite.sh`, since 2026-11-21), then invokes `claude -p` with `tools/nightly/PROMPT.md` to classify the finished logs under a hard 60-min watchdog timeout, logs to `~/av_runtime/logs/nightly/<date>.log`, and emails a completion summary on every exit.
- **Unity launch behavior:** No Unity. Pytest only (uses `pytest -n auto --dist loadfile` via pytest-xdist for ~7× speedup; `--dist loadfile` groups same-module tests onto one worker so MPCController's cached state doesn't leak between parallel workers).
- **Auth/permissions:** Inherits user shell `gh`/`git` auth. Runs `claude -p --permission-mode bypassPermissions --strict-mcp-config --mcp-config '{"mcpServers":{}}'` (MCP disabled — Google Calendar OAuth re-auth hangs under launchd's no-TTY context) with a $5 budget cap and a 3600s wall-clock timeout. Exports `AV_NIGHTLY_RUN=1` so hardware-sensitive perf tests can self-skip.
- **Use when:** Triggered automatically by launchd; do not run manually unless smoke-testing — it will open a real PR if it finds fixable failures.
- **Install:** `cp tools/nightly/com.philtullai.av-nightly.plist ~/Library/LaunchAgents/ && launchctl load ~/Library/LaunchAgents/com.philtullai.av-nightly.plist`
- **Uninstall:** `launchctl unload ~/Library/LaunchAgents/com.philtullai.av-nightly.plist`
- **Companion files:** `tools/nightly/PROMPT.md` (agent prompt), `tools/nightly/RUBRIC.md` (classification rules), `tools/nightly/notify.py` (email helper).
- **Email subject composition:** `compose_subject()` in `notify_on_exit` parses `data/reports/nightly_test_report.txt` (Fixed/Real-breaks/Flaky counts) and `data/reports/nightly_status.txt` (delivery= field) directly, instead of relying on the agent printing a literal summary line to stdout. Falls back to log-grep then exit-code-synthesis if the report file is missing.
- **Model (2026-09-25):** `claude -p --model claude-sonnet-5` (was `claude-sonnet-4-6`). Budget and wall-clock caps unchanged. Rationale: September's costly errors were judgement errors (H8 mis-gated twice on a rule already in memory; an 11-night 'classifier cluster' built without checking reject reasons; the `Proceed?` loop), which a stronger model addresses; cost is bounded by `--max-budget-usd`. Plan: watch two nights for budget-cap hits, then consider `claude-opus-5` for acc-sweep only (raise its cap to $15 if needed).
- **Email format (2026-09-25):** `notify_on_exit` now passes `--job <job> --log "$LOG"` to `notify.py`; the mail is the rendered HTML report (see `tools/nightly/report_render.py`) with the log tail as an appendix instead of the body.
- **Guards (2026-11-03):** `auth_ok` runs `claude auth status` before anything else — not logged in → exit 3, subject `NOT LOGGED IN — run 'claude auth login' on the Mac mini`, no `claude -p` call (7 nights 10-24..10-31 died this way, see memory `project_cli_auth_blackout_2026-10`). `check_run_did_work` compares `nightly_test_report.txt`'s mtime before/after: exit 0 with the report untouched → exit 2, subject `NO WORK DONE` (the agent read PROMPT.md as a pasted document and asked a question; 10-23, 10-24). `compose_subject` only parses a report whose first lines carry today's date, so a stale report can no longer mask a dead night. `PROMPT.md` now opens with the task sentence, not the "Read by run.sh" note.

- **Suite in the wrapper (2026-11-21):** the agent used to run pytest itself; the suite (7–21 min) passes the Bash tool's 600 s ceiling and backgrounds, and on 11-18 and 11-21 the agent's "waiting" message ended the `claude -p` session with no report (exit 2). The wrapper now runs `run_suite.sh /tmp` between the auth check and `claude -p`; the agent only reads finished logs, and the exit-2 subject carries the suite's own counts (`NO WORK DONE — the report was not written; suite: 17 failed, 5241 passed, …`).
- **Delivery snapshot (2026-11-22):** after the suite and before the agent the wrapper writes `git status --porcelain -- tests/` to `/tmp/nightly_dirty_before_<date>.txt`. `PROMPT.md` Step 6 branches, commits (`-- tests/` only), pushes and opens a PR only when `FIXES` > 0 AND that file exists and is empty; otherwise `delivery=local_only` and the agent's fix stays in the working tree. Before this the step ran `git add tests/` unconditionally: on a green night with uncommitted work under `tests/` it committed that work as "nightly: 0 fixes, 0 real breaks" (reproduced on a throwaway repo; `tests/test_nightly_run_guards.py`, delivery tests, bash and zsh).

### `tools/nightly/run_suite.sh`

- **Purpose:** The nightly suite, run by `tools/nightly/run.sh` before the agent: `pytest -m "not solve_timing" -n auto --dist loadfile --tb=short --color=no`, then the `solve_timing` tests ALONE (`nightly_pytest_timing.log` — they pass serially even at launchd Background priority, never beside 11 workers), then every failing id re-run one at a time (`-p no:xdist`), so the agent sees which failures reproduce. Writes `nightly_pytest.log`, `nightly_pytest_timing.log`, `nightly_failed_ids.txt`, `nightly_pytest_serial.log`, `nightly_pytest_summary.txt` to the out dir; appends `step1_running` / `step1_done exit= seconds=` / `step1_serial_done reproduced=K of=N` to `$HEARTBEAT`.
- **Use when:** `tools/nightly/run_suite.sh <out_dir> [pytest targets...]` (defaults `/tmp`, `tests/`). Smoke-test with a scratch out dir and one test file — the default `/tmp` is what tonight's agent reads.
- **Limits:** `SUITE_TIMEOUT` 2700 s, `SERIAL_TIMEOUT` 1200 s (watchdogs — macOS has no `timeout`), `SERIAL_MAX` 100 ids (more = a suite-wide break; the serial re-run is skipped and says so). `--color=no` because `pytest.ini` forces colour and BSD `sed` cannot strip the escapes; ids are passed as a bash 3.2 array so parametrised ids (`[0.01-9.9]`) are never globbed.

### `tools/nightly/sweep/run.sh`

- **Purpose:** Wrapper invoked by launchd at 3am local time (right after the 2am fix-tests job) to run a cross-track regression sweep. Pulls `main`, invokes `claude -p` with `tools/nightly/sweep/PROMPT.md`, which drives the `/sweep` slash command across all 6 tracks and compares scores to `tests/fixtures/scoring_baselines.json`. Logs to `~/av_runtime/logs/sweep/<date>.log`, emails a regression digest.
- **Unity launch behavior (changed 2026-11-07):** quick pass first (analyze the most recent recording per track), then PROMPT.md Step 2.5 spends up to `max_fresh_runs_per_night = 2` Unity launches — priority 1: tracks whose latest recording predates the latest commit to `control/ trajectory/ av_stack/ config/ unity/.../Scripts tracks/<track>.yml` AND whose `meta/runtime_config_json` keys differ from HEAD (a snapshot matching HEAD is a sample of HEAD); priority 2: rolling coverage, the single oldest track if older than 3 days. Until 11-07 the job was quick-only, so on a green pool it never produced a recording: nights 11-05..11-07 re-scored the same six human-session files byte-for-byte. Fresh rows are appended with `suite_history.py record <rec>` and marked `(fresh)`. Stops on second consecutive Unity failure; never forces a player rebuild at 3am.
- **Pre-flight cadence smoke test (2026-11-07):** same 10-second `start_av_stack.sh --force --skip-unity-build-if-clean` on `highway_65` as the ACC wrapper, under `caffeinate -di`, recording to `$RUNTIME/preflight_recordings`; `dt_p95 > 250ms` sets `AV_NIGHTLY_NO_FRESH_E2E=1` and PROMPT.md skips Step 2.5 (`step2.5_skipped preflight_cadence_fail` in the heartbeat). Calibration history and the five historical defects of this gate are under the acc-sweep entry below — change the threshold in both wrappers together. The `claude -p` call is now wrapped in `caffeinate -di` as well.
- **Arm identification (2026-11-07, PROMPT.md Step 1.6):** the "Production arm" line is read from the recording's `meta/runtime_config_json` (speed owner, `lateral_accel_budget_g`, `accel_tracking_measured_accel_source`, `measured_jerk_cap_enabled`) and `vehicle/brake_accel_applied_mps2`, never inferred from mtime vs commit time — nights ~173/174 credited an s_loop SpeedCompliance move to 4378d8e when every file carried 559f68f's keys.
- **Auth/permissions:** Same MCP-disabled flags as fix-tests. $10 budget cap, 5400s (90-min) hard wall-clock timeout. Exports `AV_NIGHTLY_RUN=1`.
- **Use when:** Triggered automatically by launchd; can be manually invoked via `launchctl start com.philtullai.av-sweep` for end-to-end validation.
- **Install:** `cp tools/nightly/sweep/com.philtullai.av-sweep.plist ~/Library/LaunchAgents/ && launchctl load ~/Library/LaunchAgents/com.philtullai.av-sweep.plist`
- **Uninstall:** `launchctl unload ~/Library/LaunchAgents/com.philtullai.av-sweep.plist`
- **Read-only by design:** Never commits or opens PRs. Reports regressions to the email; the human decides whether to investigate.
- **Companion files:** `tools/nightly/sweep/PROMPT.md`, `.claude/commands/sweep.md` (the playbook), `tools/nightly/notify.py`.
- **Email subject composition:** `compose_subject()` in `notify_on_exit` parses `data/reports/sweep_status.txt` directly — counts done tracks, sums regressions (delta < -2.0), counts FLAG= markers, identifies worst-delta track. **Gate verdict** is read from `data/reports/sweep_report.txt`'s canonical `GATE: ...` line so the subject reflects the same rule the agent applied (layer-≥95 AND no regressions), not a wrapper-side recomputation. Falls back to log-grep then exit-code-synthesis if files are missing.
- **Model (2026-09-25):** `claude -p --model claude-sonnet-5` (was `claude-sonnet-4-6`). Budget and wall-clock caps unchanged. Rationale: September's costly errors were judgement errors (H8 mis-gated twice on a rule already in memory; an 11-night 'classifier cluster' built without checking reject reasons; the `Proceed?` loop), which a stronger model addresses; cost is bounded by `--max-budget-usd`. Plan: watch two nights for budget-cap hits, then consider `claude-opus-5` for acc-sweep only (raise its cap to $15 if needed).
- **Email format (2026-09-25):** `notify_on_exit` now passes `--job <job> --log "$LOG"` to `notify.py`; the mail is the rendered HTML report (see `tools/nightly/report_render.py`) with the log tail as an appendix instead of the body.
- **Guards (2026-11-03):** same `auth_ok` (exit 3) / `check_run_did_work` on `sweep_report.txt` (exit 2) / dated-report rule as `tools/nightly/run.sh`. The heartbeat parse additionally requires `step0_started <today>` in `sweep_status.txt` and dedupes to the LAST `step_track_<name>_done` line per track before counting. The empty-task failure hit this job on 11-01 and 11-03 (`feedback_nightly_prompt_misread_as_task`).

### `tools/nightly/acc-sweep/run.sh`

- **Purpose:** Wrapper invoked by launchd at 4am local time daily (after fix-tests at 2am, lateral sweep at 3am) to verify ACC scenarios in `tracks/scenarios/*.yml` against the gate criteria embedded in each scenario's YAML header. Drives the `/acc-sweep` slash command. Logs to `~/av_runtime/logs/acc-sweep/<date>.log`.
- **Unity launch behavior:** Step 2 default is `--quick` mode (analyze most recent matching recording per scenario, mark SKIPPED if none newer than 7d). Step 2.5 then auto-invokes `/e2e tracks/scenarios/<name>.yml` for SKIPPED/FAIL/WARN scenarios up to a soft cap of `max_fresh_runs_per_night = 5` Unity launches — converts "no data" results into actual verdicts. Cap protects the 90-min wall ceiling and bounds Unity-launch-under-launchd risk. Priority order: SKIPPED, FAIL, WARN, then (2026-11-07) POST-COMMIT-STALE PASS — a PASS recording that predates the latest commit to `control/ trajectory/ av_stack/ config/ unity/.../Scripts` AND whose snapshot keys differ from HEAD, exposure-matched classes first — then ROLLING COVERAGE, the single oldest PASS recording if older than 3 days, one per night. Before 11-07 the budget only ever went to SKIPPED/FAIL/WARN, so a 14/14 PASS pool was never re-recorded by the job (11-05..11-07: 0/5 cap used three nights running, no nightly recording at all). The staleness check's `git log` path list now includes the code directories, not just `config/` and the scenario YAML.
- **Pre-flight cadence smoke test (added 2026-05-06, repaired 2026-08-12):** Before invoking `claude -p`, the wrapper runs a 10-second `start_av_stack.sh --force --skip-unity-build-if-clean` on `highway_65` and parses `camera/timestamps` for `dt_p95`. If `dt_p95 > 250ms` it sets `AV_NIGHTLY_NO_FRESH_E2E=1`; PROMPT.md honors that env var and skips Step 2.5 entirely, marking would-be re-seeds as `verdict=SKIPPED reason="preflight_cadence_fail"`. Purpose is to stop the 4-AM-Unity-starvation pattern (2026-05-05 G1 diagnosis) from poisoning the email with infra-bug-masquerading-as-control-bug data.
  - **This gate failed 94 consecutive nights (2026-05-06 → 2026-08-11) and produced a total ACC data blackout.** Three independent defects, all fixed 2026-08-12:
    1. **Threshold was unpassable.** Camera delivery is quantized to 76.9 ms (13 FPS) steps; starvation drops whole frames rather than lowering the base rate. Measured p95: healthy 76.9–153.8 ms, starved 364.3 ms. The old `100ms` threshold sat *below* the healthy p95, so it could only pass with zero dropped frames in 10 s. Recalibrated to **250 ms**, which sits between the two populations with margin. Note `p50` is 76.9 ms on healthy *and* starved runs — **do not gate on p50, it does not discriminate.**
    2. **No `--skip-unity-build-if-clean`,** so the smoke test attempted a full Unity build nightly. While the Editor licence was lapsed, every build failed and no recording was produced.
    3. **Measured the wrong file.** It read `files[-1]` (newest `*.h5` by mtime) regardless of whether the smoke test created it, so when the run failed it silently scored a *previous* recording. It now requires a recording newer than the smoke test's start time, else returns `9999` and fails honestly.
  - **If you change the threshold, recalibrate against both populations** — a known-healthy interactive run and a known-starved one. The numbers are in the comment block in `run.sh`.
  - **Two further fixes 2026-08-13, after the repaired gate ran for real:**
    4. **`caffeinate -di` now wraps the smoke test, not just `claude -p`.** It previously covered only the agent invocation, so at 4 AM the smoke test launched Unity into a display-asleep, GPU-throttled context and measured **409 ms** — versus **153 ms** for the identical command run interactively. The gate was measuring starvation it had caused itself, and that false FAIL then blocked the caffeinated agent run that followed. **Any Unity launch in a nightly wrapper must be inside `caffeinate`.**
    5. **Smoke-test recordings now go to `$RUNTIME/preflight_recordings`,** not `data/recordings`. These are ~200-frame / 10-second stubs; left in the main pool they become the newest recording for `highway_65`, and `latest_per_track()` in the nightly sweep then scores a 17-second straight-only run as a full lap (observed 2026-08-13: a 216-frame run scored 99.9, flagged untrustworthy in the report). The measurement reads from `PREFLIGHT_REC_DIR`.
- **Sleep prevention:** The `claude -p` invocation is wrapped in `caffeinate -di` so macOS idle/display sleep doesn't kick in mid-run. Covers the entire subprocess tree including any Unity processes spawned by Step 2.5 `/e2e`.
- **Auth/permissions:** Same MCP-disabled flags as fix-tests/sweep. $10 budget cap, 5400s (90-min) hard wall-clock timeout. Exports `AV_NIGHTLY_RUN=1`.
- **Use when:** Triggered automatically by launchd; can be manually invoked via `launchctl start com.philtullai.av-acc-sweep` or `/acc-sweep --fresh` for end-to-end validation during the day.
- **Install:** `cp tools/nightly/acc-sweep/com.philtullai.av-acc-sweep.plist ~/Library/LaunchAgents/ && launchctl load ~/Library/LaunchAgents/com.philtullai.av-acc-sweep.plist`
- **Uninstall:** `launchctl unload ~/Library/LaunchAgents/com.philtullai.av-acc-sweep.plist`
- **Read-only by design:** Never commits or opens PRs. Per-scenario PASS/FAIL/WARN/SKIPPED/AMBIGUOUS verdicts in the email digest; `data/reports/acc_sweep_report.txt` has the full report.
- **Companion files:** `tools/nightly/acc-sweep/PROMPT.md`, `.claude/commands/acc-sweep.md` (the playbook), `tools/nightly/notify.py`.
- **Email subject composition:** `compose_subject()` in `notify_on_exit` parses `data/reports/acc_sweep_status.txt` per-scenario lines (`scenario_<name>_done verdict=<X>`), counts each verdict type, computes gate=PASS (no FAILs) or gate=FAIL.
- **Known V1 limitation:** ACC scenarios share `track_id` with their base track in `recording_provenance`. Disambiguation is best-effort (filename + ACC-data-presence + recency). A `recording_provenance.scenario_id` field is on the deferred roadmap (see `docs/agent/tasks.md`).
- **Model (2026-09-25):** `claude -p --model claude-sonnet-5` (was `claude-sonnet-4-6`). Budget and wall-clock caps unchanged. Rationale: September's costly errors were judgement errors (H8 mis-gated twice on a rule already in memory; an 11-night 'classifier cluster' built without checking reject reasons; the `Proceed?` loop), which a stronger model addresses; cost is bounded by `--max-budget-usd`. Plan: watch two nights for budget-cap hits, then consider `claude-opus-5` for acc-sweep only (raise its cap to $15 if needed).
- **Email format (2026-09-25):** `notify_on_exit` now passes `--job <job> --log "$LOG"` to `notify.py`; the mail is the rendered HTML report (see `tools/nightly/report_render.py`) with the log tail as an appendix instead of the body.
- **Guards (2026-11-03):** `auth_ok` now runs BEFORE the Unity pre-flight (the 7 dead nights each burned a 10 s Unity launch first); `check_run_did_work` on `acc_sweep_report.txt` (exit 2); dated-report rule. `compose_subject` dedupes `acc_sweep_status.txt` to the LAST `scenario_<id>_done verdict=` line per scenario and ignores `_e2e_done` lines — the agent legitimately writes SKIPPED first and PASS/FAIL after a Step-2.5 re-seed (13 occurrences by 11-01, `feedback_heartbeat_invariant_in_prompt`); the old `grep -c` over-counted both.

### `tools/nightly/process-health/run.sh`

- **Purpose:** Wrapper invoked by launchd every Sunday at 5am (moved from 4am to make room for daily acc-sweep at 4am) to generate a weekly process-health Pareto digest. Pulls `main`, invokes `claude -p` with `tools/nightly/process-health/PROMPT.md`, which drives the `/process-health` slash command. Reads `data/reports/improvement_log.json`, computes Paretos by `process_stage` and detection efficiency, and emails the digest.
- **Email subject composition:** `compose_ph_subject()` parses `data/reports/process_health_<DATE>.md` for `Total entries: **N**` and the first non-zero stage in the Process Stage Pareto, building `PROCESS_HEALTH stage=Design(64%) entries=14`. Falls back to log-grep then exit-code if the report file is missing.
- **Unity launch behavior:** No Unity. JSON read + counts only.
- **Auth/permissions:** Same MCP-disabled flags. $6 budget cap (was $3 until 2026-11-22: on 10-18, 11-08 and 11-15 the report was written and the retro step then hit the $3 cap, so three good weeks mailed as exit-1 failures), 1800s (30-min) wall-clock timeout. Exports `AV_NIGHTLY_RUN=1`.
- **Use when:** Triggered automatically Sundays. Skip if `data/reports/improvement_log.json` is missing — wrapper will report "log empty" and exit cleanly.
- **Install:** `cp tools/nightly/process-health/com.philtullai.av-process-health.plist ~/Library/LaunchAgents/ && launchctl load ~/Library/LaunchAgents/com.philtullai.av-process-health.plist`
- **Uninstall:** `launchctl unload ~/Library/LaunchAgents/com.philtullai.av-process-health.plist`
- **Companion files:** `tools/nightly/process-health/PROMPT.md`, `.claude/commands/process-health.md`, `tools/nightly/notify.py`.
- **Model (2026-09-25):** `claude -p --model claude-sonnet-5` (was `claude-sonnet-4-6`). Budget and wall-clock caps unchanged. Rationale: September's costly errors were judgement errors (H8 mis-gated twice on a rule already in memory; an 11-night 'classifier cluster' built without checking reject reasons; the `Proceed?` loop), which a stronger model addresses; cost is bounded by `--max-budget-usd`. Plan: watch two nights for budget-cap hits, then consider `claude-opus-5` for acc-sweep only (raise its cap to $15 if needed).
- **Email format (2026-09-25):** `notify_on_exit` now passes `--job <job> --log "$LOG"` to `notify.py`; the mail is the rendered HTML report (see `tools/nightly/report_render.py`) with the log tail as an appendix instead of the body.
- **Guards (2026-11-03):** `auth_ok` (exit 3) and `check_run_did_work` on `process_health_<DATE>.md` (exit 2: the file did not appear), same shape as the daily wrappers.

### `tools/nightly/notify.py`

- **Purpose:** Send a Gmail SMTP email notification for the nightly job. Reads creds from `/Users/philtullai/ai-agents/duckAgent/.env` (reusing duckAgent's existing Gmail SMTP config). Pure stdlib — no pip deps.
- **Use when:** Invoked from `tools/nightly/run.sh`'s EXIT trap; not normally run manually.
- **Manual test:** `echo "test body" | python3 tools/nightly/notify.py "test subject"`
- **Required env (loaded from duckAgent's .env if not already set):** `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASS`, and one of `INSIGHTS_EMAIL` / `EMAIL_TO`.

## Analysis / Replay Scripts (Offline)

These scripts replay recordings offline and do not require Unity runtime interaction.

### `tools/analyze/replay_trajectory_locked.py`

- **Purpose:** Lock trajectory reference to source recording while re-running control path.
- **Default perception mode:** Segmentation default.
- **CV override:** `--use-cv`.

### `tools/analyze/replay_control_locked.py`

- **Purpose:** Lock control outputs (steer/throttle/brake) to source recording.
- **Default perception mode:** Segmentation default.
- **CV override:** `--use-cv`.

### `tools/analyze/run_latency_noise_suite.py`

- **Purpose:** Stage-4 deterministic latency/noise stress matrix on trajectory-lock replay.
- **Default perception mode:** Segmentation default.
- **CV override:** `--use-cv`.

### `av_stack/fall_detector.py` (module, not a script)

- **Purpose:** detects the vehicle falling off the world. Tracks are a bare `MeshCollider` exactly `roadWidth` (7.2 m) wide with **no terrain, ground plane, or shoulder** — leaving the road means falling into void.
- **Confirmed occurrence:** `recording_20260506_042710.h5` (H9, 2026-05-06) fell 46.7 m (pos.y 0.80 → −45.93, never recovered) with 12.5 m lateral offset and 172° roll. Nothing detected it as a fall; it scored as an ordinary out-of-lane + e-stop.
- **Two signatures, either sufficient:** descent rate above `descent_rate_mps` (4.0) for 3 consecutive frames, or all four `wheel_contact_normal_y` at 0 for `airborne_frames` (5).
- **Do NOT use an absolute drop threshold.** The first implementation did and false-positived on BOTH graded tracks — hill_highway and hill_g1 legitimately descend ~5 m. Descent *rate* is the physical discriminator: max_speed × max_grade = 25 × 0.10 = 2.5 m/s is the ceiling for any legitimate descent, while the H9 fall reached 47.65 m/s and the steepest grade peaks at 0.72 m/s.
- **Runtime:** `av_stack/orchestrator.py` ends the run `post_fall_grace_s` (2.0 s) after a fall, so the event is captured but the remaining Unity time is not spent recording a vehicle falling.
- **Config:** `stack.fall_detection.{enabled,descent_rate_mps,airborne_frames,post_fall_grace_s}`. Set `enabled: false` to disable without a code revert.
- Tests: `tests/test_fall_detector.py` (15) — the grade negative-cases are the important half.

### `tools/analyze/analyze_ride_comfort.py`

- **Purpose:** ISO 2631-1 frequency-weighted ride comfort — MSDV (Motion Sickness Dose Value), `a_w` RMS, and dominant oscillation frequency, for both the lateral (path weave) and longitudinal (speed hunting) axes.
- **Unity launch behavior:** None — offline over an existing recording.
- **Invocation:** `--file <path>` or `--latest`, optional `--window T0 T1` to restrict to a time range.
- **Why it exists:** every other comfort gate is an amplitude percentile and therefore frequency-blind. Measured on `highway_h3`, the visible lane weave is **0.243 Hz** — inside the ISO motion-sickness band (0.1–0.5 Hz) and *below* the ride-comfort band (0.5–80 Hz) that accel/jerk P95 target. A 0.24 Hz weave and a 3 Hz shake with identical P95 score the same and feel nothing alike.
- **Discriminates where the ACC oscillation metric saturates:** across 5 A/B pairs it separated the two MPC reference modes cleanly (MSDV median 8.35 → 5.86, ISO verdict "uncomfortable" → "fairly uncomfortable").
- **Not yet wired into the scoring layers** — it reports, it does not gate. See T-METRIC-MSDV-WIRE.
- Tests: `tests/test_ride_comfort.py` (18).

### `tools/analyze/run_ab_batch.py`

- **Purpose:** Batch A/B runner for a single config parameter, with robust median/quartile stats over N paired trials. This is the promotion gate for config changes (CLAUDE.md requires ≥5 runs).
- **Unity launch behavior:** Launches Unity once per trial — `2 × --repeats` runs total.
- **Invocation:** `--param <dotted.key> --a <baseline> --b <treatment> --repeats 5 --track-yaml tracks/<t>.yml [--config <overlay>]`. Resolve the dotted key against the loaded YAML; e.g. `trajectory.mpc.mpc_e_lat_reference_mode`.
- **ALWAYS check `first_failure_frame` in the summaries before trusting any metric.** If it is not `n/a`, runs were terminating early and every other statistic is computed over a truncated prefix. On 2026-08-13 a hairpin batch reported a clean-looking `lateral_error_rmse 0.055 vs 0.029` that was measured over ~20 frames before an e-stop in all 10 trials.
- **2026-08-13 fixes:**
  1. `--fixed-start-t` defaulted to `0.0` and was *always* passed through as `--start-t`, silently overriding each track's own `start_distance`. `hairpin_15.yml` declares `start_distance: 3.0`; at `t=0.0` the car starts off-lane and every trial e-stopped at ~frame 19 with `gt_left_offroad`, invalidating the batch while still printing plausible numbers. Default is now `None` — the track YAML wins unless you explicitly pass a value.
  2. Added `--skip-unity-build-if-clean` to the per-trial launch. An A/B never changes Unity C#, and rebuilding the player every trial dominated wall time.
- **Camera stride (2026-11-25):** trials record 1 camera image in 22 by default (`--camera-stride`, else `AV_RECORD_CAMERA_STRIDE`, else 22), passed to the launcher as `--camera-stride`. A 5-pair batch is ~0.5 GB instead of ~10 GB. Pass `--camera-stride 1` when a trial will be replayed through the perception / control replay tools. `run_gate_and_triage.py` is NOT strided: its triage step replays camera frames.
- **Use when:** promoting any config change. Do not promote on single runs — see the hairpin case above, where a single-run 0.6-point "gate crossing" was run-to-run noise that 5 pairs refuted.

### `tools/analyze/run_gate_and_triage.py`

- **Purpose:** Acceptance-gate evaluation plus the triage engine's pattern detectors (20+ known signatures). Writes a bundle to `data/reports/gates/<UTC>_gate/` containing `decision.json`, `gate_report.json`, `triage_packets/<recording>.json` and `failure_packets/<recording>/packet.json`.
- **Unity launch behavior:** None by default (offline over existing recordings). Only launches Unity with `--execute-gates`.
- **Invocation:** takes **`--recordings <path> --recording-track-ids <track_id>`**, *not* a positional path and *not* `--latest`. A bare positional path errors with `unrecognized arguments`.
- **Where the answer is:** `triage_packets/*.json` → `what_failed_first` (phase/frame/type/description) and `trigger_reasons`. `failure_packets/*/packet.json` → `root_cause_bucket`. The stdout JSON only carries counts.
- **2026-08-13 fix:** `_extract_run_metrics` used `float(curve_intent_diag.get("<key>", 0.0))` for four `curve_intent_*` fields. `.get(key, default)` returns the *stored* value when the key exists with a `None` value, so the default never applied and the tool crashed with `TypeError: float() argument must be ... not 'NoneType'` on any recording whose curve-intent diagnostics were unpopulated. Now uses the `(… or 0.0)` idiom already used elsewhere in the same function.
- **Use when:** diagnosing any recording — run it *before* manual investigation, since its detectors catch known patterns instantly.

### `tools/analyze/counterfactual_layer_swap.py`

- **Purpose:** Stage-5 matrix (trajectory-lock + control-lock) and attribution scorecard.
- **Default perception mode:** Segmentation default.
- **CV override:** `--use-cv`.

### `tools/analyze/validate_nmpc_cold_start.py`

- **Purpose:** Phase 0 oracle for the NMPC sign-determinism fix (2026-05-02). Reproduces the SLSQP cold-start saddle behavior at `kappa=0` with non-zero `e_lat` and shows the proposed seed value across a sweep of `(e_lat, gain)` pairs. Used to confirm root cause and tune the cold-start seed gain before touching the controller code.
- **Use when:** Investigating any future BLAS-determinism regression in NMPC, or when tuning `cold_start_e_lat_seed_gain` / `cold_start_e_lat_seed_max_frac` in `NMPCParams`.
- **Manual:** `python3 tools/analyze/validate_nmpc_cold_start.py --gain-sweep`

### `tools/speed_utilization.py`

- **Purpose:** Speed-limit utilisation — did the car use the road it was given? Reports `v / speed_limit` (product truth) and `v / min(speed_limit, target_speed)` (system truth; isolates governor / tracking-budget defects from the deliberately low research target) over eligible frames (after 10 s startup, not ACC-following, not e-stopped, not braking toward a lower posted limit), plus % of eligible time under 0.70 and the **binding cap** at those frames (target / velocity_profile / curve_cap / comfort). Added 2026-09-25 (T-METRIC-SPEED-UTILISATION) after hill_highway scored 97.6 while driving 15 mph on a 25 mph road and s_loop turned out to run at half its posted limit. **Report-only** — no score is changed; proposed gate: vs-allowed median ≥ 0.85 and ≤ 10 % of time under 0.70.
- **Use when:** `python3 tools/speed_utilization.py <recording.h5>`, or via `analyze_drive_overall.py` (section "SPEED UTILISATION"). Nightly lateral sweep reports the vs-allowed median per track.
- **Tests:** `tests/test_speed_utilization.py` (synthetic HDF5; eligibility rules, both ratios, attribution).

### `tools/nightly/prune_recordings.py`

- **Purpose:** nightly recording retention (2026-10-01, after `data/recordings` reached 156 GB and the disk 99 %). Deletes `data/recordings/recording_*.h5` that are NOT referenced anywhere in the repo (tests/fixtures, tests, tools, docs, .claude, config, tracks — goldens, ACC references, doc citations), NOT newer than `--keep-days` (14), NOT among the newest `--keep-per-track` (3) per `track_id`, and NOT written in the last 10 min. Dry run by default; `--apply` deletes.
- **"Referenced" (2026-11-25):** the recording's stamp (`YYYYMMDD_HHMMSS`) appears literally in one of those files, with or without the `recording_` prefix and the `.h5` suffix. Until then only the full file name counted, so a citation such as `recording_20261115_030228` in `docs/agent/tasks.md` protected nothing. A name assembled in code (`f"recording_20261111_{s}.h5"`) cannot be seen at all: write it in full — `tests/test_recording_retention.py` fails on one built around a partial stamp.
- **Use when:** called automatically at the end of `tools/nightly/sweep/run.sh` and `tools/nightly/acc-sweep/run.sh`; run by hand with no flags to preview (the flag defaults ARE the nightly policy — the wrappers pass only `--keep-days` / `--keep-per-track`). Prints `RECORDINGS_PRUNE deleted=<n> freed_gb=<x> pool_gb=<y> pool_files=<n> free_gb=<z> bound=<off|ok|binding(n=..)|UNMET(short_gb=..)> log_expired=<n>` and writes one manifest per run, never over an existing file: `data/reports/prune/prune_<date>_<HHMMSS>.json` for `--apply`, `…_dryrun.json` for a preview (two prunes run each night — before 2026-11-25 the second one overwrote the first one's `prune_<date>.json`).
- **Citation expiry (2026-11-25, `--log-citation-days` 45; 0 = never):** every citer pins a recording for good EXCEPT the two dated work logs, `docs/agent/tasks.md` and `docs/agent/current_state.md`, where a citation lives as long as the entry that makes it (the nearest `## ` / `### ` / `**T-` entry heading above it). A **task** entry (the heading names `T-…`) releases its recordings 45 days after the newest date in a heading that says it is finished — `DONE`, `FIXED`, `LANDED`, `PROMOTED`, `REFUTED`, `RESOLVED`, `CLOSED`, `COMPLETE`, `WITHDRAWN`, `SUPERSEDED`, in capitals — and does not say `OPEN`; a **journal** entry (any other dated heading) 45 days after its date. No date, no closing word, or `OPEN` → the citation stays, so closing a task is what releases its inputs. An undated `## ` heading is a standing section (live); an undated `### ` that names no task is a sub-heading of its entry. To keep a recording past its entry, cite it in any other scanned file (`architecture.md`, `performance.md`, a test, a fixture). An expired recording still passes through the ordinary rules; its manifest row carries `"rule": "log_citation_expired"`. Replayed over the 334 committed revisions of the two logs: no citation flips back from expired to live.
- **Pool bound (2026-11-25, `--max-pool-gb` 60, `--min-free-gb` 30, `--bound-keep-days` 2; 0 = that bound off; GB = 2**30):** the 14-day window was the only bound, so two days of full-rate batch runs (776 files, 105 GB) took the disk to 97 %. When the kept pool exceeds the cap, or the volume would have less than the floor free, the OLDEST `recent` recordings older than 2 days go until it fits (`"rule": "pool_bound"`). Referenced, newest-per-track and younger recordings are never taken: if they alone exceed the bound the line says `bound=UNMET(short_gb=…)` and the exit code stays 0 — read the line. The bound shortens the window; it does not stop a burst younger than 2 days — that is the launcher's free-space guard and the batch tools' camera stride.
- **Companion:** the same wrappers export `AV_RECORD_CAMERA_STRIDE=22` (by hand: `start_av_stack.sh --camera-stride 22`; `run_ab_batch.py` does it by default) so nightly recordings keep every 22nd camera image (≈1 Hz at the real ~21.6 Hz). `data/recorder.py` writes zero placeholders in between (gzip → ~1 KB) so `camera/images` stays 1:1 with frames; `camera/image_is_placeholder` / `camera/topdown_image_is_placeholder` flag them and `recording_provenance.camera_stride` records the stride. PhilViz serves the nearest earlier kept image; `replay_perception*.py` / `replay_control_locked.py` refuse strided recordings. The stack itself sees every frame — storage only, no A/B needed. Tests: `tests/test_recording_retention.py`.

### `tools/analyze/analyze_drive_overall.py`

- **Purpose:** PRIMARY end-to-end drive evaluation tool. Combines path-tracking accuracy, control smoothness, perception quality, trajectory quality, system health, and safety metrics into one comprehensive report.
- **Use when:** You want a single-command verdict on whether a recording reflects healthy or degraded behavior across the whole stack.
- **§3 "Oscillation Growth windows" lines (2026-11-09, T-METRIC-OSC-GROWTH-END-WINDOW):** `drive_summary_core.oscillation_envelope_growth()` — the Control "Oscillation Growth" deduction is the pooled slope of the DEMEANED at-car error envelope within stationary stretches (2-s windows whose `curvature_map_abs` varies < `OSCILLATION_STATIONARY_DKAPPA` and speed trend < `OSCILLATION_STATIONARY_ACCEL_MPS2` over the window ± `OSCILLATION_STATIONARY_SETTLE_S`; a stretch of ≥ `OSCILLATION_GROWTH_MIN_WINDOWS` counts only when Spearman ρ ≥ `OSCILLATION_GROWTH_MONOTONE_RHO_MIN`); arcs count. §3 prints one line per stretch (`t0–t1 κ (R) v n rms→rms slope ρ GROWING|stable|short`) and `NOT MEASURABLE` when no stretch qualifies. Kill-switch `scoring_registry.OSCILLATION_GROWTH_WINDOWS = "legacy_straight"` (the 2026-04 metric: `control/mpc_e_lat` — the LOOKAHEAD quantity — on MPC frames, straight-only windows, one regression across the run; it scored the end-of-run arc phase and the launch ramp and was blind to the growing 0.5 Hz LMPC oscillation on sweeping's / hill's arcs). PhilViz triage `osc_slope`, issue `lateral_oscillation_growth` and layer-health flag `oscillation_growth_stretch` read the same function through `scoring_frames.oscillation_growth`. Never compare a Control oscillation-growth number across 2026-11-09.
- **§3 `solver=` token + §26 "LMPC solver dispatch" line (2026-11-09, T-LMPC-ARC-OSCILLATION-GROWTH-R100):** every stretch line names the QP structure that drove it (`actuator` / `kinematic` / `mixed(…)`, `(reconstructed)` on recordings before the 2026-11-09 fields) via `tools/lmpc_dispatch.py`, and §3 / §26 print the gate, the in-band dwell, the actuator fraction and the switches on arcs — on the 11-08 hill runs every GROWING arc was a kinematic-solver arc. Read the token before attributing a Control oscillation-growth delta to the controller.
- **§3 `ref_gap=` token + §26 "LMPC writer references" block (2026-11-10, T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3):** every stretch line carries the mean camera − inter-frame e_lat gap over the stretch (`tools/lmpc_writers.py`), and §26 prints both writers' references (camera `mpc_e_lat_reference_source` / mode, inter-frame at-car), the lookahead-cost Ld and source, the inter-frame firing fraction, the arc gap with a TWO-references flag, and per arc stretch the at-car offset, the implied camera hold fraction (−offset ÷ gap) and the count-model estimate. A non-zero `ref_gap=` means the two LMPC writers steer to different references and the steady arc offset is the cadence regime's hold-fraction compromise — read it before attributing an arc offset to a gain (hill 11-09: gap +0.15, −0.08 m inside asleep, 0 … −0.05 awake).
- **§3 `slip=` token + §26 "LMPC heading state" line (2026-11-10 evening, T-GT-HEADING-IS-BODY-NOT-COURSE):** every arc stretch line carries the body slip (body − travel), and §26 prints `heading_verdict`, ψ_qp − course and the slip with the `mpc_heading_error_source` arm; the per-arc chain line shows `ψ_qp`, `course−road` and `slip` side by side. A non-zero ψ_qp on a steady arc with course−road ≈ 0 is the heading SOURCE, not a weight.
- **§3 `leff=` token + §26 "LMPC plant gain" block (2026-11-10, T-LMPC-LOOP-DESIGN-CORRECT-MODEL items 1–2):** every arc stretch line carries the plant's implied steer-to-yaw wheelbase tan(wheel)/κ (`tools/lmpc_plant_gain.py`), and §26 prints the verdict (`model_matches_plant` / `mismatch:…`), the interface ratio (sent ÷ QP), implied vs model L_eff, the writers' command ratio, the plant DC gain and per arc the chain QP → sent / inter-frame → Unity → wheel with the measured heading bias. Read it before attributing an arc offset to a weight: on the 2026-11-10 one-reference runs it read interface 0.70, L_eff 3.5–3.7 vs 3.21, writers 0.74–0.77.
- **Speed Utilisation section (2026-09-25):** report-only line from `tools/speed_utilization.py` — see that entry. Wrapped in try/except so a metric failure can never break the report.
- **§29 "LANE COMPLIANCE" (2026-11-08, T-CAP-MULTILANE-HIGHWAY Phase 0):** `lane_compliance.format_summary` + the lane-change and unintended-crossing lists; `report-only` until `control/target_lane_index` exists, then `SCORED n`.
- **§28b "Tyre" line (2026-11-08, T-UNITY-SPEED-SIGNAL-NOISE-5-7MPS):** `wheel_slip_by_speed` summary + |slip| median per m/s bin + the `tyre_substeps` arm; `⚠ LIMIT CYCLE (plant)` means every longitudinal number in that speed band belongs to the tyre, not the controller.
- **§28b "Plant near limit" line (2026-11-08, T-UNITY-SPEED-PREVENTION-BAND):** `throttle_band_response` + `clamp_events` — the share of the commanded throttle the wheels got above 0.90 of the posted limit, v/limit median, and hard-clamp firings; `n/a` with the legacy-band description when `vehicle/throttle_effective` is absent (pre-rebuild player). `⚠ LEGACY BAND` = the plant, not the controller, holds the car under the limit.
- **§28b "Posted limit" line (2026-11-08, T-LONG-POSTED-LIMIT-NOT-IN-TARGET):** `posted_limit_unbound` fraction (`target_speed_final` above `vehicle/speed_limit`), `OK` / `⚠ UNBOUND (legacy chain: Unity clamp held the car)`, the share of frames whose owner is `posted_limit` (the profile's value IS the posted ceiling) and `posted_limit_backstop`, and the profile's `control/profile_posted_limit_mps` at the car. The "Speed hold" line above it now measures against min(target, posted limit).
- **§28b "Speed hold" line (2026-11-07, T-LONG-ARC-SPEED-SHORTFALL):** `tools/longitudinal_delivery.speed_hold_authority` on planner-owned steady frames — median / p10 of `v − target_speed_final`, dead-zone fraction (reported, not judged), the recording's `speed_loop_mode`, and the outer loop's own accel (`control/longitudinal_speed_loop_accel_mps2`) where recorded. Verdict `OK` / `⚠ SHORTFALL` (|median| > 0.05 m/s) / `n/a` (ACC-owned or pre-2026-10-18 fields). Read it before any speed-utilisation or SpeedCompliance verdict: on s_loop the profile's 5.60 m/s is 0.70 × the limit, so the layer flips on a ±0.1 m/s hold error.
- **Plant identification by steering injection (2026-10-11, T-LATERAL-LMPC-SPEED-MARGIN):** `tools/sysid_injection.py` (`InjectionConfig`) generates a Schroeder multisine that `AVStack._pf_send_control` adds to the steering command AFTER the controller when `experiment.steering_injection.enabled` (base config: OFF; overlays `config/exp_sysid_v{08,10,12,14}.yaml` and `exp_sysid2_*` switch it on with a speed target). The applied excitation is written frame-exact to `data/reports/sysid/injection_<recording>.npz` at `stop()`. `tools/analyze/sysid_steer_injection.py <rec.h5> [...] [--json out]` estimates P(f) = S_yr/(S_ur+S_rr) at the tones (plant steer→cross-track and steer→yaw, actuator command→angle, loop sensitivity |G_ur|), aligning the sidecar to the recording by cross-correlating the sent command with `vehicle/steering_input` (falls back to regenerating r from the config). Results 2026-10-11: `data/reports/sysid/sysid_2026-10-11_highway_mixed.json`; 2026-11-08 (sub-stepped tyre, amplitude 0.10 and 0.25): `data/reports/sysid/sysid_2026-11-08_injection.json`. **Per-rad contract (fixed 2026-11-08):** `|P| per rad` divides the cross-track by the ACTUAL wheel angle (`vehicle/steering_angle_actual` ≡ `vehicle/wheel_steer_angle_actual`, degrees, after the actuator), so it is compared with the actuator-FREE Ackermann response v²/(L·ω²) (`ackermann_per_rad`; the summary prints `x Ackermann` and `L_eff from yaw`). Before the fix it was compared with `kinematic_model`, which keeps the actuator 1/(1+sτ) and the pre-tyre-fix K_us 0.0046 — a ×2.0 bias at 12 m/s that read the 10-11 tyre as 'the kinematic model' (0.4–0.5 of Ackermann) and the 11-08 tyre as '1.9× kinematic' (0.7–0.96). A per-rad ratio well above ~1.1 (the car-origin l_r·ψ̇ term adds ≈ 1.05) is a measurement defect, never a plant property. The per-UNIT columns (`|P_d|` vs `kin+act/u`) keep the actuator on both sides and are unchanged. Never run with the injection on as a production drive; a 0.25-peak excitation on mixed_radius R40/R60 ends in an off-road e-stop (the window on the R200 is still usable).
- **LMPC closed-loop oracle (2026-10-11, T-LATERAL-LMPC-SPEED-MARGIN, calibrated):** `tools/analyze/lmpc_closed_loop_oracle.py` runs the production `MPCSolver` in a straight-line loop with the same multisine against the identified plant (kinematic + understeer, actuator τ 0.25 s with the measured gain per speed, 2-frame delay, Smith predictor, lookahead error) and prints loop sensitivity and plant gain at the tones for production vs candidate variants, at three stack rate limits. Calibrated against the ID runs (|P_d| within 10–20 %, sensitivity 5–7× at 7.6–11.6 m/s); does not model the error-scheduled rate limiter, so it under-predicts the 13.5 m/s cliff — use for ranking, certify in Unity.
- **LMPC arc oracle (2026-11-09, T-LMPC-ARC-OSCILLATION-GROWTH-R100, Phase 0.5 — NEGATIVE RESULT, kept as plumbing):** `tools/lmpc_loop_oracle.py`
  closes the loop through the production `VehicleController.compute_control` (camera writer, Smith predictor, κ-scheduled q_lat, gate dispatch,
  curvature_sign) AND `compute_interframe_steering` (the inter-frame writer on 20 Hz state packets: fires in 0.80 of 70 ms cycles / 0.08 of 34 ms
  ones vs 0.90 / 0.06 recorded; at-car e_lat, signed map κ, dt clamped 0.025–0.10 s) around the sign-contract harness's `Path` / `UnityFramePlant`
  in Unity's frame, with the pipeline delay as a TIME, a per-frame dt pattern (`CADENCE_ASLEEP` 34/70 ms, `CADENCE_AWAKE` 50 ms) and named plants
  (`PLANT_2026_11_08`: DC gain 1.0 — wheel/desired 1.03–1.07 on the 11-08 arcs; the 0.87 of 233841 is the 0.25 s lag at 0.45 Hz — τ 0.25, delay 0.10,
  lateral 1.0 × Ackermann; `PLANT_2026_10_11`: lateral 0.45). Every run is scored by the production `oscillation_envelope_growth()` plus the steady
  arc offset; a multisine after the controller gives |G_ur| at the tones. `--acceptance` is the gate: ±κ symmetry (PASSES), 12 m/s straight sensitivity
  1.4–1.7× (FAILS: 2.6–3.7×), R100 @ 8.9 offsets per solver −0.083 / −0.002 (FAILS: the steady state depends on how long each writer's command is held,
  which drifts in Unity with the 5 ms beat between 20 Hz state packets and the 35/70 ms capture), the kinematic-vs-actuator split (FAILS: no growth).
  Per the plan's STOP rule the oracle is NOT a ranking instrument for the two-writer loop; the ungating was certified in Unity in both cadence regimes.
  `tests/test_lmpc_oracle_arc.py` pins the plumbing and the negative result (`test_acceptance_gate_is_the_recorded_negative_result`, marker slow).
  Run: `python3 tools/lmpc_loop_oracle.py --acceptance [--cadence asleep|awake|both] [--plant 1108|1108mid|1011]` · `--rank` (candidate table, read
  only when the gate passes). Harness geometry caps an arc at 170° (`ARC_MAX_DEG`).
  2026-11-10: `--rank` also prints the three reference arms (`REFERENCE_ARMS`: P lookahead / C1 at-car / C2 at-car + lookahead cost) — direction
  only (at-car moves the R100 offset toward zero in every cell; the oracle's own −0.15 m at-car load is not Unity's).
- **LMPC solver dispatch helper (2026-11-09, T-LMPC-ARC-OSCILLATION-GROWTH-R100):** `tools/lmpc_dispatch.py::solver_dispatch(f)` — which QP structure
  (kinematic / actuator-augmented) drove each frame: `control/mpc_actuator_model_active` + `control/mpc_q_lat_effective` when recorded (2026-11-09+,
  `source='recorded'`), else the controller's hysteresis state machine replayed on `vehicle/speed` with the snapshot's gate (`reconstructed`); plus
  `in_band` (LMPC frames inside gate ± hysteresis), `dwell_in_band_frac`, `switches` / `switches_on_arc` (|κ_map| ≥ 0.003), `arc_speed_median_mps`;
  `solver_label(d, a, b)` → `actuator` / `kinematic` / `mixed(…)` (+`(reconstructed)`). Consumers: lint `lmpc_solver_dispatch`, analyze §3 `solver=`
  token per stretch + §26 "LMPC solver dispatch" line, PhilViz issue `lmpc_solver_switch_on_arc`, triage `lmpc_gate_at_operating_speed`, layer-health
  flag `lmpc_gate_band`. Arm overlay for the A/B: `config/exp_ab_lmpc_gate_9.yaml` (legacy gate 9.0; base = 0). Tests `tests/test_lmpc_dispatch.py`,
  `tests/test_philviz_lmpc_dispatch_consumers.py`.
- **LMPC writer references helper (2026-11-10, T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3):** `tools/lmpc_writers.py::writer_references(f)` — the two
  LMPC steering writers' QP inputs per frame: camera `control/mpc_e_lat` (+ `mpc_e_lat_reference_source`), inter-frame `control/interframe_last_e_lat`
  (valid where `interframe_updates_this_cycle > 0`), their gap, the geometry identity `e_car + Ld·sin ψ − ½Ld²κ_mpc` (Ld = `vehicle/ground_truth_lookahead_distance`,
  6.0 m) and its residual, the LMPC / arc masks, `control/mpc_preview_ld_m` (2026-11-10+); `arc_stretches` / `stretch_summary` (gap, at-car offset,
  implied camera hold fraction −offset ÷ gap, count-model estimate T/(k+1) per cycle — an ESTIMATE, phase-blind); `writer_gap_report(f)` → verdict
  `one_reference` / `two_references` (|arc gap| > 0.03 m) / `no_arc_frames` / `no_interframe` / `no_lmpc` / `absent`; `reference_arms(f_or_cfg)`
  reads the three arms (`mpc_e_lat_reference_mode`, `mpc_lookahead_cost_enabled`, `mpc_lookahead_cost_distance_source`, `interframe_extrapolation.enabled`).
  CLI: `python3 -m tools.lmpc_writers <rec>…`. Consumers: lint `lmpc_writer_reference_gap`, analyze §3 `ref_gap=` + §26 block, PhilViz issue
  `lmpc_writer_reference_gap`, triage `lmpc_two_reference_offset` (metrics `lmpc_writer_gap_m`, `lmpc_cam_hold_frac`, `lmpc_writer_arc_offset_m`,
  `lmpc_preview_ld_m`), layer-health flag `lmpc_writer_gap`. Arm overlays: `config/exp_ab_lookahead_reference.yaml` (P, the production camera writer, explicit),
  `config/exp_ab_camera_only_legacy_ref.yaml` (C3, inter-frame off — the hold-fraction proof; halves the camera rate), `config/exp_ab_at_car_no_preview.yaml`
  (+ `_h2`) (C1: one at-car reference for both writers — measured 2026-11-10, gap 0, offset = model load, NOT promoted; the promotion candidate). Tests `tests/test_lmpc_writer_references.py`, `tests/test_philviz_lmpc_writer_consumers.py`, `tests/test_recorder_two_writer_fields.py`,
  `tests/test_mpc_lookahead_cost.py::TestOnePreviewDistance`, `tests/test_lateral_sign_contract.py::TestOneReferenceTwoWriters`.
- **LMPC command chain + plant gain helper (2026-11-10, T-LMPC-LOOP-DESIGN-CORRECT-MODEL items 1–2):** `tools/lmpc_plant_gain.py::arc_plant_gain(f)`
  — per LMPC arc stretch, the steering command in ONE unit (the speed-dependent max steer both the QP and Unity normalise by): QP output
  (`control/mpc_steering_normalized`, 2026-11-10+; reconstructed from `control/steering ÷ max_steering` before) → camera sent → inter-frame sent
  (`control/interframe_steering_sent`) → Unity input → desired° → wheel°; the plant's steer-to-yaw wheelbase **tan(wheel)/κ** (3.54–3.67 m on the
  11-10 arcs vs the legacy model's 2.5/0.78 = 3.21), the **interface ratio** sent ÷ QP (0.70 legacy = `control.lateral.max_steering` applied to the
  LMPC; 1.0 `speed_map`), the **writers' command ratio** inter-frame ÷ camera (0.74–0.77 legacy: the camera path fed the stale measured wheel as the
  actuator state), the plant DC gain wheel ÷ desired (1.02) and the measured heading bias per arc. `model_arms(f_or_cfg)` reads the six arms
  (`mpc_output_units`, `mpc_plant_gain_model` + `mpc_plant_leff_m`, `mpc_actuator_gain_ratio`, `mpc_ff_decomposition_actuator_consistent`,
  `mpc_actuator_state_source`). CLI `python3 -m tools.lmpc_plant_gain <rec>…`. Consumers: lint `lmpc_command_interface`, analyze §3 `leff=` token +
  §26 "LMPC plant gain" block, PhilViz issue `lmpc_model_gain_mismatch` / triage `lmpc_model_dc_gain_mismatch` / flag `lmpc_model_gain_mismatch`.
  Tests `tests/test_lmpc_plant_gain.py`, `tests/test_philviz_lmpc_plant_gain_consumers.py`.
- **Lane model — the reference lane as a Python object (2026-11-11, T-CAP-MULTILANE-HIGHWAY Phase 1–2):** `av_stack/lane_model.py::LaneModel`
  (`lane_count`, `lane_width_m`, `ego_lane_index`, `target_lane_index`, `center_offset(i)` = (i − (N−1)/2)·w, `cross_track_to(i)` +right,
  `from_vehicle_state(vsd)` — Phase 1 fields `groundTruthLaneCount` / `groundTruthLaneWidthM` or, on a pre-rebuild player, 2 lanes derived from the
  two recorded centre offsets). `av_stack/track_geometry.py::lane_layout(track_cfg)` / `actor_lane_offset_m(actor, layout)` are the Python twin of
  Unity's TrackLoader defaults (`lanes` 2, `lane_width_m` road_width/lanes, `ego_lane` right; actor `lane: i` replaces `lane_offset_m`). The orchestrator
  helper `_lane_reference_cross_track(vsd)` feeds BOTH LMPC writers (`trajectory.lane_reference_source: lane_model | unity_selected`); recorded
  `control/target_lane_index`, `control/lane_reference_source`, `control/lane_reference_cross_track_m`, `ground_truth/lane_count`,
  `ground_truth/lane_width_m`, `vehicle/radar_fwd_target_lane_index`. **`tools/lane_model_replay.py [rec…]`** rebuilds the model from a recording's GT
  fields and reports max |Δ| vs Unity's selected-lane cross-track (goldens: 0.000000 m); `tools/lane_compliance.py::lane_reference_identity(f)` is the
  shared helper of lint `lane_reference_identity` (FAIL-class), analyze §29 "Lane reference" line, PhilViz issue `lane_reference_mismatch` / triage
  `lane_reference_identity_broken` / flag `lane_reference_mismatch`. Tests `tests/test_lane_model.py`, `test_lane_model_replay.py`,
  `test_lane_reference_hand_off.py`, `test_track_coverage.py::TestLaneLayout`.
- **`tools/analyze/lane_change_scenario_gate.py <rec.h5> [--json] | --latest-per-scenario`** (T-NIGHTLY-LANE-CHANGE-SCENARIO, 2026-11-14): the nightly ACC
  sweep's VERDICT for the lane-change scenarios L2 / L3 / L4 / L5 on highway_3lane (exit 0 PASS / 1 WARN / 2 FAIL / 3 not a lane-change scenario). One
  expectation table per scenario (`EXPECTATIONS`, keyed by the recording's `recording_provenance.track_id` = the YAML stem) applied to facts read through
  the SAME helpers the scorer and the lint use (`tools/lane_compliance`, `tools/lane_change_analysis`, `invariant_lint.lint_path`,
  `drive_summary_core.analyze_recording_summary`): changes (direction / outcome / completion), the planner's recorded reasons, justified aborts
  (`aborted_follower` with a negative margin — unpenalised), the abort's excursion over the WHOLE abort window (commit → the return path's end; bound
  0.9 m = the body on the origin side of the divider), progress at the abort, the car's accel p95 vs the planner's a_rem, the GT lane table's follower gap
  at each commit, collisions, TTC on ACC-active frames, lint FAIL / WARN, every layer ≥ 95 except Perception. FAIL = a universal safety gate or a header
  expectation; WARN = a header number without a registry constant (peak path error 0.13, the 0.95 m/s² promotion bar) or a lint WARN. Prints a
  `note:` line in the sweep's note-column shape and `VERDICT:`; `--latest-per-scenario` = one row per scenario on the newest ≥ 200-frame non-experiment
  recording (the sweep's picker, restricted). `acc_pipeline_analysis` Card 1 / 2 bars are NOT gates on these scenarios (the lead is passed by design).
  **L3b (2026-11-15):** `highway_3lane_l3b_late_follower_commit_past` — commit_past_not_abort, commit_past_was_unreachable (clearance − margin < 0),
  first_change_succeeds, follower_gap_after_change (≥ 5 m, `vehicle/lane_traffic_follower_gap_m` in the PHYSICAL lane; lane count from `ground_truth/lane_count`,
  the table is padded to 4 columns). `tools/nightly/report_render.py` row ids accept a `b` suffix (`L3b`).
  **L3c (2026-11-16, T-TRAFFIC-REACTIVE-ACTORS):** `highway_3lane_l3c_reactive_aggressive_follower` — L3b's checks with the follower gap bar at 10 m plus
  `follower_brakes_within_b` (the reactive follower's hardest `vehicle/traffic_actor_idm_accel_mps2` ≥ −3.0, `REACTIVE_DECEL_MAX_MPS2`); renderer ids accept `b`/`c`/`d`.
  **L3d (2026-11-16, T-TRAFFIC-DENSE-FOLLOWERS):** `highway_3lane_l3d_two_reactive_followers` — L3c's table plus `chain_no_contact` (FAIL when two actors
  come closer than `ACTOR_CONTACT_MIN_GAP_M` 2.0 = the IDM min gap, or no actor ever followed an actor; Unity raises no actor-to-actor contact event, so
  `vehicle/traffic_actor_leader_gap_m` on `leader_kind == 1` frames is the evidence). **Attribution (both L3c and L3d):** `reactive_actor_facts` splits each
  reactive actor's hardest IDM accel at the ego's first `commit` — `follower_brakes_within_b` reads the AFTER-commit value of every actor (the ego's doing),
  `spawn_settled` (WARN) the BEFORE-commit value (an actor spawned under its IDM equilibrium is the scenario's placement). The un-windowed minimum the L3c
  check read until then would have charged a second follower's spawn transient to the ego. The text report prints one line per reactive actor, a
  `chain` line (deeper ÷ nearer follower, report-only) and commit-past decisions as `commit-past @ …` (they used to print as ABORT lines).
  **C1 (2026-11-27, O2):** `i79_nb_km37_c1_pass_and_return` — pass and return on a real two-lane corridor. A scenario is a lane-change
  scenario when it has a table in `EXPECTATIONS` (the `highway_3lane_l` prefix is no longer the test; a scenario file whose `# Verdict:` header
  names this tool must have one — `TestTables`). C1 is L5's table in the corridor's lane indices (ego lane 1: pass 1 → 0, return 0 → 1); its
  promotion bar is a WARN at car p95 > 0.968 × that change's own `a_rem` (`CORRIDOR_ACCEL_P95_WARN_FRACTION` = 0.95 / (0.10 g) — the 11-13 bar
  as a fraction of the planner's a_rem, which moves with the budget and the change's duration; the L tables keep their 0.95 constant). The FAIL
  (`car_within_budget`, a_rem + 0.05) is universal and unchanged. C2 / C3 are following scenarios: no table, exit 3.
  **C4 (2026-11-29, O2):** `i79_nb_km37_c4_abort_accelerating_follower` — the abort of a pass on the corridor. L3's table in the corridor's
  lane indices plus two checks L3's does not make: `aborted_change_is_the_pass` (the aborted commit's ends are 1 → 0 — each abort record now
  carries `commit_from` / `commit_to`) and lane-end membership in `later_changes_legitimate` (every change is 1 → 0 or 0 → 1). No promotion
  bar on the car's lateral accel, as on L3. `abort_records(events, …)` is the pure function behind `gather()`'s abort list (`TestAbortRecords`).
  C5 (`i79_nb_km3_c5_brake_to_stop`) and C6 (`i79_nb_km37_c6_steady_follow_blocked`, 2026-11-30 — C1's lead with the passing lane occupied,
  steady following across the km 37 descent, sag and climb) and C7 (`i79_nb_km53_c7_stop_go_free_lane`, 2026-12-02 — C2's stop-and-go lead with the
  passing lane FREE, followed since the lead-aware in-time guard) are following scenarios: no table, exit 3. C6's twin is
  `tests/acc_closedloop_harness.run_corridor_steady_follow_rolling(cadence=...)` (`TestCorridorSteadyFollowRolling`): `run_closedloop` takes
  `grade_profile` (ego station → grade, read from the scenario file by `track_grade_profile`) so the controller's feed-forward and the plant see
  the grade change sign under the car; it sized the scenario (a 10 m/s lead is not caught before the sag ends). Since 2026-12-01 `run_closedloop` also takes `free_flow_profile` / `planned_accel_profile`
  (ego station → the planner's free-flow target / its v·dv/ds, mirroring `grade_profile`; a constant profile is the constant scalar bit for bit) and
  `run_curve_cap_with_lead(cadence=..., lead_speed=12.0 | None)` drives a 12 m/s car behind a lead through a 6.86 m/s curve cap (`curve_cap_profile`,
  s_loop's R40) — `tests/test_acc_closedloop.py::TestCurveCapWithLead`, whose strict xfail is T-ACC-CURVE-OWNER-WITH-LEAD-UNTESTED. Harness twins:
  `tests/lane_change_harness.run_corridor_abort_accelerating_follower` (three passes — the follower's clock is read from a constant-follower
  pass; 62 s holds the abort, the pass and the return; tests `tests/test_lane_change_behavior.py::TestCorridorAbortAcceleratingFollower`) and
  `tests/acc_closedloop_harness.run_corridor_brake_to_stop(cadence="awake" | "asleep")` (tests
  `tests/test_acc_closedloop.py::TestCorridorBrakeToStop`, both frame patterns; its fourth test was the strict-xfail reproducer of
  T-ACC-STANDSTILL-GAP-CREEP until the launch admission of 2026-11-29) and `run_corridor_stop_then_go(cadence=..., grade_rad=...)` (the
  lead stops, stands and leaves again; `TestStandstillLaunchAdmission` — the restart delay it reads is harness-only, no Unity scenario
  does it). Arm key `acc.standstill_launch_mode` (`idm_admission` = a standing car launches only when IDM at
  `acc.standstill_launch_speed_mps` is not braking, the DEFAULT since 2026-11-29; `legacy` = the dataclass default): kill-switch arms
  `config/exp_ab_standstill_launch_legacy.yaml` and, for the ACC scenarios (a `--config` replaces the scenario's own overlay),
  `config/exp_ab_standstill_launch_legacy_acc_{corridor,hill_highway,highway}.yaml`. **The lane-change harness builds the controller's speed limit from `safety.max_speed`,
  as the orchestrator does** — it is the LMPC's hard `v ≤ v_max` row; until 2026-11-29 it read `control.longitudinal.max_speed`, equal on
  the highway overlay and 2 m/s lower on the corridor's, where every solve above 12.0 m/s was infeasible and Pure Pursuit took over. The
  trace column `lmpc_fallback` records the fallback per frame, and `regime` is the controller's own value again.
  Tests `tests/test_lane_change_scenario_gate.py` (pure `evaluate()` on synthetic facts + the picker + one real recording when present). Found on its
  first run: the L3 abort swung the car 1.03 m toward the aborted lane (T-LANE-CHANGE-ABORT-PATH-SIZING) and lint `lmpc_heading_source`'s slip rule was
  stale under `course_yaw_lead`. Email renderer `tools/nightly/report_render.py` accepts `L\d` ids; playbooks `.claude/commands/acc-sweep.md`,
  `tools/nightly/acc-sweep/PROMPT.md`, `.claude/commands/e2e.md` / `run.md` carry the contract and the l2–l5 aliases.
  Since 2026-11-14 evening (T-LANE-CHANGE-ABORT-REACHABLE-SET): `body_in_origin_lane_after_abort` (FAIL, the scorer's abort crossings),
  `abort_decision_reachable_set` (FAIL, the lint's reachable-set rules), `abort_excursion_design` (WARN 0.55 m), and the planned body clearance next to the
  measured excursion. `tools/lane_change_analysis.py` §29 prints "ABORT … reachable set: body clearance …" / "COMMITTED PAST THE ABORT POINT …" per decision;
  `decision_contract` judges an abort with clearance < 0 and a commit-past with clearance ≥ 0 inside the ceiling under `abort_decision: reachable_set`.
  Since 2026-12-02 (T-LC-IN-TIME-BRAKING-LEAD) each commit line is followed by `in-time prediction … s (rule; bar …); replay … s` — the guard's recorded
  prediction (`control/lane_change_in_lane_predicted_s`) and `replay_in_lane_prediction` from the recording's leader table through the planner's own
  `predict_in_lane_time_s` (the snapshot's `acc` block rebuilds the IDM) — and `in_time_prediction_misses` prints `in-time prediction MISSED @ …` for a
  failed change the guard had predicted to fit; the issue detector, triage `lane_change_prediction_bias` and the health flag read that one helper.
- **`tools/lane_change_analysis.py <rec.h5>`** (T-CAP-MULTILANE-HIGHWAY Phase 3, 2026-11-12): the behaviour layer's decisions (MOBIL terms at each
  commit, aborts, the ACC owner through the manoeuvre), the decision contract (incentive / safety / permission / budget / regime) and the
  reference-path replay (ref_ct ≡ rfo − offset; the recorded offset follows the minimum-jerk path in distance travelled rebuilt from the commit
  frame). ONE helper for the scorer's lane-change substitution (`scored_at_car_series`, `LATERAL_ERROR_LANE_CHANGE_MODE`), lint
  `lane_change_reference_replay` / `lane_change_decision_contract`, analyze §29 and the PhilViz consumers. **`tests/lane_change_harness.py`**:
  the closed-loop lane-change harness (ACC point-mass plant + sign-contract lateral plant + production controllers + N scripted actors;
  `run_l1_scripted` / `run_l2_pass_slow_lead` / `run_l3_abort` / `run_l4_stay_when_unsafe`, `score()` writes the trace as a recording and grades it
  with the real LaneCompliance scorer); `python3 tests/lane_change_harness.py` prints the L2 summary. **2026-11-13:** `run_scenario(..., body_slip=True,
  slip_scale=1.35)` adds Unity's measured steady sideslip (β = κ_car·(a − b·v²) × scale) to the body heading and forms the LMPC heading state with the
  ORCHESTRATOR's `_lmpc_heading_error_rad` (unbound on a SimpleNamespace owner), so `mpc_heading_slip_curvature_source` is exercised as in the stack —
  the reproducer of the 11-12 gate (0.33 m under `road_gt`, 0.15–0.20 under `reference`); `body_slip=False` is the 11-12 harness bit-for-bit.
  `curvature_bias(f)` (per manoeuvre: e/κ slope, corr, lag, body slip vs β_ss(κ_path, v), what the slip model subtracted) is the analyze §29 "tracking vs path"
  line, the PhilViz issue `lane_change_offset_tracks_curvature` / triage `lmpc_slip_unsubtracted_on_planner_path` / flag `lane_change_curvature_bias` and the
  lint `lmpc_heading_source` path-arc clause — an error ∝ κ with no lag is a heading-state bias, not a lag.
- **Course vs body heading per arc (2026-11-10 evening, T-GT-HEADING-IS-BODY-NOT-COURSE):** the same helper's stretches carry
  `travel_minus_road_deg` (the travel direction from `vehicle/position`'s ±4-frame central difference minus Unity's road tangent — on a steady
  arc the travel direction IS the course and the kinematic heading error is 0, so this reads the GT tangent's own bias: −0.002° after the
  centred tangent), `body_slip_deg` (body − travel: the WheelCollider car's steady sideslip, mixed R200 +0.39°, sweeping R300 −0.27°, hill
  R100 +0.06°, sign of the turn), `course_delta_recorded_deg` (Unity's `vehicle/course_delta_deg`, 2026-11-10 evening player) and
  `qp_heading_minus_course_deg` (`control/mpc_e_heading` − course: what the QP was driven on beyond the course). Report keys `heading_verdict`
  (`qp_heading_is_course` / `qp_heading_carries_body_slip`), `heading_source` (`mpc_heading_error_source` arm: `body_minus_slow_slip` production —
  body − LP(β, `mpc_heading_slip_filter_tau_s` 3 s) in the orchestrator helper `_lmpc_heading_error_rad`; `course` = the UNSTABLE negative result,
  journal #74; `body` = legacy), `body_slip_deg`; band
  `HEADING_SLIP_BAND_DEG` 0.1°; `stretch_slip_label()` → analyze §3 `slip=+0.39°`. `heading_vs_course(f, n)` is the per-frame pair. Consumers:
  lint `lmpc_heading_source` (WARN names the slip and the source — fix the SOURCE, never q_heading), analyze §26 "LMPC heading state" line + per-arc
  `ψ_qp / course−road / slip` columns, PhilViz issue `lmpc_heading_body_slip` / triage `lmpc_heading_source_body` / flag `lmpc_heading_body_slip`.
  Tests `tests/test_lmpc_plant_gain.py::TestHeadingIsBodyNotCourse`, `tests/test_lmpc_heading_source.py`.
- **LMPC gain-hold derivation (2026-11-10, item 2):** `tools/lmpc_gain_hold.py` — drives the production `MPCController` offline at five (κ, v)
  points and measures the QP's steady DC gains K_e (Unity-norm per m of at-car error) and K_ψ (per rad) for the legacy chain (×0.7 interface, L 2.5,
  g 0.78, double-counted actuator-row FF) and the fixed set, then scans one state-weight scale w (q_lat, q_heading, κ-gain) for a hold of today's
  Unity-domain gains. RESULT 2026-11-10: today K_e −0.29 / −0.22 per m (8.8 / 12 m/s), K_ψ −2.0 per rad; no single w holds both within 10 %
  (w 0.20: K_e matches, K_ψ +33 %) → production runs the corrected model at its DESIGN gain; `config/exp_ab_lmpc_gain_hold_w05.yaml` is the
  lower-gain informational arm. Run: `python3 tools/lmpc_gain_hold.py` (exit 2 = STOP). Test `tests/test_lmpc_gain_hold.py` pins the result.
  **2026-11-13:** `python3 tools/lmpc_gain_hold.py gains [--kappa 0.0048] [--speeds 9.9,12,14.5]` prints the production loop vs SPEED: the QP's
  zero-error command against the path's feedforward need (ratio 1.000 = the steady command is the model's inverse — no FF under-delivery), K_e, K_ψ,
  K_ψ/K_e and the effective r_steer_rate / q_lat the schedules produce (T-LMPC-LOOP-GAIN-VS-SPEED Phase 0: K_e 0.453 → 0.284/m from 9.9 → 14.5 m/s
  is the κv² fade + the saturating steer map, by design; no schedule arm moves the lane-change error). Read it before attributing a κ-proportional
  offset to a weight or a feedforward.
  Arm overlays: `config/exp_ab_lmpc_legacy_interface.yaml` (the 2026-11-10-morning LMPC on the one-reference base).
- **ACC jerk gate label (2026-11-04):** section 22 prints the gate from `scoring_registry.ACC_JERK_P95_GATE_MPS3` (it had carried the literal "≤ 4.0" through two gate changes; the PASS/FAIL flag was always the scorer's). Registry constants are imported, never retyped.
- **SpeedCompliance layer (2026-10-11, T-SCORE-SPEED-COMPLIANCE):** `drive_summary_core.analyze_recording_summary` adds a seventh layer from `tools/speed_utilization.compute_speed_utilization(path)` + `score_speed_compliance()` (weight `scoring_registry.SPEED_COMPLIANCE_WEIGHT` 0.08, others × 0.92; absent with six-layer weights when < 30 eligible frames; kill-switch `SPEED_COMPLIANCE_LAYER_ENABLED`); summary carries `speed_utilisation` beside `cap_reason`; `analyze_drive_overall.py` prints the layer in the score breakdown. `speed_utilization.py` now takes its time base from `vehicle/unity_time` when present. Goldens re-based (s_loop 89.0, hill_highway 94.8, mixed_radius 98.3, sweeping_highway 98.5).
- **Scorer work-package step 1 (2026-10-10, T-METRIC-ACC-COMPOSITE-2026-10 / T-METRIC-UNCAP / T-METRIC-DEADBAND):** `drive_summary_core.critical_layer_cap()` replaces the overall 79/59 step cap with a continuous one (`scoring_registry.OVERALL_CRITICAL_CAP_MODE`, `"step"` restores; summary carries `cap_mode`); goldens re-based s_loop 94.0 / hairpin_15 50.2. `acc_pipeline_analysis._compute_acc_score` Tracking is post-convergence vs the IDM equilibrium + convergence time (`ACC_SCORE_TRACKING_WINDOW`, `"full_run"` restores), `_sign_flips_per_min(deadband=)` with `ACC_SCORE_OSC_DEADBAND_MPS2` 0.315 / `ACC_SCORE_HUNTING_DEADBAND_M` 2.0, soft-knee caps via `_soft_cap` (`ACC_SCORE_SOFT_CAPS`), a whole-run engage/disengage edge term in Behavior (`ACC_SCORE_ENGAGE_EDGES_*`), and `_post_convergence_mask(..., target_gap)` ignores frames whose EQ exceeds `ACC_POST_CONV_EQ_MAX_OVER_TARGET` × target (IDM EQ diverges near free-flow). Card 5 output adds `tracking_window`, `conv_time_s`, `engage_edges`. Composites and the two capped goldens are not comparable across this date.
- **ACC jerk gate re-based (2026-10-07, provisional):** `scoring_registry.ACC_JERK_P95_GATE_MPS3` 4.0 → 15.0 and the emergency gate 10 → 37.5 because measured jerk scales with 1/dt² and the old values were calibrated on the synthetic clock (real-clock readings: H2 7.8, H8 8.4, H4 2.9 m/s³). Re-derive after a week of real-clock nights; longer term replace the frame-rate-dependent measured-jerk gate with a fixed-cutoff or commanded-jerk metric (T-METRIC-JERK-CADENCE). Pre-10-05 recordings re-scored on `unity_time` read 14–20 m/s³ but carry 20 Hz-stamp jitter — do not calibrate from them.
- **Time base (2026-10-05):** `drive_summary_core.select_time_base()` swaps `data['timestamps']` for `vehicle/unity_time` (fallback `vehicle/stream_front_last_realtime_s`, then the recorded array) when present, same length, strictly increasing and > 1 s; A recorded clock whose span agrees with `vehicle/unity_time` within 5 % is kept as `recorded_verified` (post-10-05 files — the loop's own cadence; differentiating against the 20 Hz vehicle-state stamp manufactures false steering-jerk spikes); only a synthetic clock is replaced. `TIME_BASE_SCORING="recorded"` restores the old behaviour. Summary carries `time_base`, `time_base_field`, `recorded_over_base_ratio`; section 2 prints them. Baselines re-frozen 2026-10-05. The Unity side (`CameraCapture.cs`) sends real time from the same day, so new recordings have ratio ≈ 1.0.
- **Clock audit (2026-09-29, T-CLOCK-SYNTHETIC-CAPTURE-TIMESTAMP, report-only):** `drive_summary_core.compute_clock_audit(f)` puts `clock_audit` in the summary and section 2 prints two `CLOCK AUDIT` lines. `vehicle/timestamps` (= camera/control timestamps) is Unity CameraCapture's synthetic `captureClock` (advances 1/targetFPS = 1/13 s per capture) and runs ~1.7–2.0× faster than `vehicle/unity_time`; every dt-derived metric on the recorded clock (accel, jerk, steering rate, cadence, the "13 FPS") is under-reported by that ratio (jerk by ratio²). The audit shows recorded-vs-Unity spans, the ratio, the real frame rate (~21.6 Hz) and raw accel/jerk P95 on both clocks. Scoring is unchanged until the time base is switched (user decision — see tasks.md).
- **Lateral-error frame (2026-09-28, T-METRIC-LATERAL-ERROR-FRAME):** section 2 now prints `Lateral Error [at_car frame]` plus the lookahead-frame ref_x RMSE in brackets. Both this tool's own loader and `tools/drive_summary_core.py` call `select_lateral_error_frame()` (in the core) which swaps `control/lateral_error` (ref_x: the reference point's offset 3.7–7.2 m ahead, `= d + Ld·sin ψ + ½Ld²κ`) for Unity's at-car road-frame cross-track `ground_truth/selected_lane_cross_track_road_frame_at_car` (fallback `control/mpc_gt_cross_track_road_frame_at_car_m`; zero-majority treated as missing), negated into ref_x sign so every downstream metric — RMSE/P95, out-of-lane, centered %, apex/late-turn-in classification, the 0.40 m comfort gate — moves together. Kill-switch: `scoring_registry.LATERAL_ERROR_SCORING_FRAME = "lookahead"`. Summary carries `lateral_error_frame`, `lateral_error_at_car_field`, `lateral_error_lookahead_rmse/p95`, `lateral_error_at_car_rmse/p95`; the arc-chord `CURVATURE_FLOOR_COEFF` floor applies to the lookahead frame only. Baselines (`tests/fixtures/scoring_baselines.json`, `tests/conftest.py`) were re-frozen on the same goldens; s_loop/hairpin_15 breach the drift floors for real (0.35 / 0.60 m RMS at the car) and are strict xfails via `GOLDEN_BELOW_FLOOR`.

### `tools/tracks/osm_corridor_to_track.py`

- **Purpose:** a real road section as a track YAML (T-CAP-REAL-CORRIDOR-I79): an OpenStreetMap carriageway (Overpass JSON, `out geom tags;`) plus USGS
  3DEP elevation (NED 10 m via OpenTopoData, cached next to the OSM file) → `tracks/corridors/<name>.yml` in the existing vocabulary (straight / arc /
  grade / speed_limit_mph, track-wide lanes). Curvatures and piece boundaries are a least-squares fit to the source positions, refined greedily (best split
  per step, to 1.5 m or no 5 cm gain; only arcs gentler than 20 km are written straight); the header reports the
  fit (start-aligned and shape error), the OSM ways and the ODbL attribution. Generated files are never hand-edited — regenerate.
- **Unity launch behavior:** None (offline; network for the elevation API on first use of a section).
- **Use when:** ranking a corridor for sections (`rank`), or writing one (`build --start-km … --length-km …`). Raw downloads live in the gitignored
  `data/osm_cache/`.
- **Example:** `python3 tools/tracks/osm_corridor_to_track.py rank --osm data/osm_cache/i79_pa_motorway.json --window-km 6 --step-km 3`;
  `python3 tools/tracks/osm_corridor_to_track.py build --osm data/osm_cache/i79_pa_motorway.json --start-km 53.2 --length-km 4.5 --name i79_nb_km53_climb --out tracks/corridors/i79_nb_km53_climb.yml`.
- **Test:** `tests/test_osm_corridor_to_track.py` (synthetic road recovery, grade / bridge / overpass profile, chaining, every committed corridor file).

### `tools/ci/check_config_regression.py`
- **Purpose:** diff `config/av_stack_config.yaml` (and the `mpc_*.yaml` overlays) against a base commit and flag keys in `SCORING_CRITICAL_PARAMS` — the informational CI check named in CLAUDE.md "Config change detector".
- **Usage:** `python3 tools/ci/check_config_regression.py --base HEAD~1 [--critical-only]`.
- **Maintenance rule (2026-11-08):** every behaviour arm or kill-switch that goes into the recording snapshot (`invariant_lint.ARM_KEYS`) goes into `SCORING_CRITICAL_PARAMS` in the same commit — the report on d1f5567 (outer speed loop, five new keys) read "0 scoring-critical" because the list stopped at the speed governor. Now carries `speed_loop_*`, `accel_tracking_measured_accel_source`, `measured_jerk_cap_enabled` under `longitudinal_control`. Since 2026-11-24 the key also carries the instant its switch came to exist (`ARM_KEY_SINCE_UTC`; the lint's entry below says how).

## Debug Visualizer (PhilViz)

The `tools/debug_visualizer/` tree powers the in-browser playback + diagnostics dashboard. Backend modules expose health and triage data to the visualizer; the server is the entry point.

### `tools/analyze/lint_recording_invariants.py`

- **Purpose:** CLI twin of `tools/debug_visualizer/backend/invariant_lint.py` — prints the recording's contract findings (FAIL first, with the improvement-log precedent) or `--json`. Runs the scorer for the layer-arithmetic check unless `--no-score`. Exit 2 = any FAIL, 1 = any WARN, 0 = clean, so wrappers can gate on it.
- **Use when:** Step 0 of `/diagnose` (`.claude/commands/diagnose.md`), before `analyze_drive_overall.py`; on any recording whose lateral/jerk/sign numbers look wrong; on the first recording of an A/B (the `snapshot_arm_keys` finding says whether the arm can be asserted).
- **Checks (2026-11-07):** `speed_hold_authority` added — WARN when planner-owned steady frames sit off `target_speed_final` with the command inside the deadband (T-LONG-ARC-SPEED-SHORTFALL); arm key `control.longitudinal.speed_loop_mode` added to `ARM_KEYS` (recordings before 2026-11-07 evening WARN `snapshot_arm_keys` on it, as the 11-04 keys did).
- **Experiment recordings (2026-11-09, T-LINT-INJECTION-ARM):** `invariant_lint.experiment_arm(f_or_snapshot)` names the experiment a recording was made under — `steering_injection` from the snapshot key `experiment.steering_injection.enabled` (recorded since 2026-11-09, in `ARM_KEYS`; older recordings WARN `snapshot_arm_keys` on it) or `overlay:<exp_*.yaml>` from `config_overlay_path` for the 2026-10-11 / 11-08 injection files — else None. On one, `steer_gain_by_speed` SKIPs (the excitation is added after the recorded command, so the actual/commanded ratio is diluted by construction; the 2026-11-09 test-nightly REAL_BREAK on recording_20261108_234030 read −0.48 at 8–10 m/s), the report carries `experiment_arm` and the text header prints `EXPERIMENT=… (not a track sample)`. Every freshest-per-track picker rejects it: the sweep's `latest_per_track()` (memory `reference_hdf5_track_id`, inline check, twin in `brake_actuator_map.py`), `suite_history.latest_per_track()` and the lint test's `_fresh_per_track()`. Two launch-intent tags joined it on 2026-11-25: `start_override:ego_initial_speed` (snapshot `track.ego_initial_speed_source: launch_option`) and `start_override:start_position` (snapshot `track.start_position_source: launch_option` — `--start-distance` / `--start-t` / `--start-random` moved the start); neither adds steering excitation, so `steer_gain_by_speed` is judged on them.
- **LMPC solver speed gate (2026-11-09, T-LMPC-ARC-OSCILLATION-GROWTH-R100):** `invariant_lint.check_lmpc_solver_dispatch` WARNs when LMPC frames
  dwell inside the two-solver gate's hysteresis band (> 20 %) or the QP structure switches on an arc (|κ_map| ≥ 0.003) — the operating point sits ON
  the gate and the entry transient picks the solver (hill 164254: 62 % in 8.5–9.5 m/s, switches on arcs at frames 428 / 901); SKIP with one solver
  (gate 0, the production value since 2026-11-09, or actuator off). `trajectory.mpc.mpc_actuator_speed_gate_mps` joined `ARM_KEYS`. Reads
  `tools/lmpc_dispatch.py`.
- **LMPC writer references (2026-11-10, T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3):** `invariant_lint.check_lmpc_writer_references` WARNs when the
  camera-frame and inter-frame LMPC writers steer to different references — mean |`control/mpc_e_lat` − `control/interframe_last_e_lat`| on LMPC arc
  frames with an inter-frame send > 0.03 m — naming both sources, the worst stretch's at-car offset and the camera hold fraction it implies (hill
  11-09: gap +0.145, −0.09 m, hold 0.61); SKIP without LMPC frames, inter-frame sends or arc frames; PASS = one reference. Four keys joined `ARM_KEYS`:
  `trajectory.mpc.mpc_e_lat_reference_mode`, `mpc_lookahead_cost_enabled`, `mpc_lookahead_cost_distance_source`, `control.interframe_extrapolation.enabled`.
  Reads `tools/lmpc_writers.py`.
- **LMPC command interface + plant gain (2026-11-10, T-LMPC-LOOP-DESIGN-CORRECT-MODEL items 1–2):** `invariant_lint.check_lmpc_command_interface`
  WARNs on LMPC arc frames when the sent command is not the QP output (interface 0.70 = `control.lateral.max_steering` applied to the LMPC), the
  plant's tan(wheel)/κ is not the model's DC wheelbase within 10 % (3.54–3.67 vs 3.21 legacy), or the inter-frame writer commands differently from
  the camera writer at the same state (0.77 legacy) — each named; SKIP without LMPC arc frames. Five keys joined `ARM_KEYS`: `mpc_output_units`,
  `mpc_plant_leff_m`, `mpc_actuator_gain_ratio`, `mpc_ff_decomposition_actuator_consistent`, `mpc_actuator_state_source`. Reads
  `tools/lmpc_plant_gain.py`.
- **Scenario overlay (2026-11-15, T-ACC-SCENARIO-OVERLAY-DROP):** `invariant_lint.check_scenario_config_overlay` — on a `tracks/scenarios/<track_id>.yml`
  recording, every key of the overlay its `# config:` header names must hold its value in the merged snapshot (CONTENT, not file name: H9's
  `lane_model_acc_highway.yaml` carries the same block and PASSes). FAIL = launched without it or on an overlay that changes a scenario key (the run is
  not a sample of the scenario — the ACC sweep re-seeds it); WARN = an `exp_*` arm that changes one; PASS on non-scenario tracks.
- **Reference velocity vs target (2026-11-15, T-LONG-REFERENCE-VELOCITY-CONFIDENCE-DERATE):** `invariant_lint.check_reference_velocity_vs_target` WARNs when
  `trajectory/reference_point_velocity` (the speed loop's reference) sits > 0.3 m/s under `control/target_speed_final` on > 5 % of planner-owned frames
  (t > 10 s, ACC inactive), naming the share the perception-confidence derate (confidence < 0.4 → × 0.5…1.0) explains — an owner outside the chain
  (`speed_owner_binding` cannot see it). Read it before `speed_hold_authority`: a shortfall there may be the reference's, not the loop's. Arm key
  `trajectory.perception_confidence_speed_scaling` joined `ARM_KEYS`.
- **Traffic actor reaction (2026-11-16, T-TRAFFIC-REACTIVE-ACTORS):** `invariant_lint.check_traffic_actor_reaction` — on `vehicle/traffic_actor_*` (per actor,
  padded to 4): FAIL when a scripted actor's speed leaves its profile (|v − v0| > 0.001) or a reactive (IDM) actor runs > 0.1 m/s above its desired speed on
  free road / outside the IDM clamp; WARN when a reactive actor braked harder than b (3.0) — attributed by `leader_kind` since L3d (2026-11-16): behind the EGO = the ego forced a hard
  brake on a road user, behind another ACTOR = a spawn below equilibrium or a chain reaction (the gate's before/after-commit split says which), no leader =
  its desired speed dropped under it; WARN when an actor-behind-actor bumper gap reaches 0 (two actors touched); values `idm_min_accel_{ego,actor}_led_mps2`,
  `idm_actor_led_frames`, `idm_min_actor_led_gap_m`; SKIP before the
  2026-11-16 player. The recording carries no per-actor `a` or actor-leader speed, so the IDM is not replayed exactly — `tests/test_traffic_reactive_actors.py`
  pins the C# formula and parameters to `idm_acceleration` and the base acc block instead.
- **Run:** `python3 tools/analyze/lint_recording_invariants.py --latest` · `python3 tools/analyze/lint_recording_invariants.py <rec> --json`

### `tools/analyze/brake_actuator_map.py`

- **Purpose:** Identify the PLANT's brake response from a recording — delivered deceleration p25/p50/p75 per brake-input bin × speed bin, coast decel, the response 0–5 frames after a brake onset, and applied-vs-measured when the player records `vehicle/brake_accel_applied_mps2`. Thin CLI over `tools/actuator_map.py` (pure numpy; shared by `invariant_lint.check_brake_gain_by_speed`, the `plant_actuator_nonlinearity` hotspot attribution / issue type, the `brake_actuator_saturation` triage pattern, the `brake_step_response` layer-health flag and `acc_pipeline_analysis.py` card 6). Brake INPUT is `vehicle/brake_torque / 5000` (what Unity received), `control/brake` as fallback.
- **Why it exists (2026-11-04, T-ACC-BRAKE-ACTUATOR-SATURATION):** Unity's WheelCollider brake locked the wheels at ANY input below ~9 m/s (brake 0.005 → −3.8 m/s² one frame later, same as brake 1.0) while the controller and the harness assumed a proportional actuator; the h6 close-gap limit cycle (jerk 7.2 m/s³) hid behind that for 25 days because every detector read the command. The contract since the deceleration-request brake is decel = 5·brake; this tool checks it in one command before and after any Unity or controller change.
- **Use when:** `/diagnose` on any slow-following comfort number; the first recording after a Unity player rebuild (arm check: `[deceleration-request arm]` vs `[ALL ZERO — legacy wheel-torque arm]`); re-identifying `tests/acc_closedloop_harness.py` plant constants (`--all-tracks` gives one verdict per track).
- **Tyre table (2026-11-08):** the single-recording output ends with `wheel_slip_by_speed` — |forward slip| median and sign-flip fraction per speed bin and the `tyre_substeps` arm (T-UNITY-SPEED-SIGNAL-NOISE-5-7MPS); the tool is the plant map for brake AND tyre.
- **Run:** `python3 tools/analyze/brake_actuator_map.py --latest` · `python3 tools/analyze/brake_actuator_map.py <rec> --json` · `python3 tools/analyze/brake_actuator_map.py --all-tracks`. Exit 1 = step response found. `--all-tracks` uses the verbatim `latest_per_track()` from memory `reference_hdf5_track_id`, which since 2026-11-09 skips experiment recordings (steer-injection arm / `exp_*` overlay — T-LINT-INJECTION-ARM); keep the two copies identical.
- **Throttle side (2026-11-08, T-UNITY-SPEED-PREVENTION-BAND):** `tools/actuator_map.throttle_band_response(speed, speed_limit, throttle, throttle_effective)` — above 0.90 of the posted limit, median `vehicle/throttle_effective / control/throttle` (legacy band ≈ 0.15 / 0 above 0.98; clamp-only player ≈ 1.0), v/limit median, cut fraction; `clamp_events(speed_clamp_active, time, speed=, clamp_cut=)` — hard-clamp frames / runs / max cut. Consumers: lint `throttle_band`, analyze §28b "Plant near limit", issue `throttle_attenuated_near_limit`, triage `unity_speed_prevention_band`, layer flags `throttle_attenuated_near_limit` / `speed_clamp_active`, `longitudinal_delivery.speed_hold_authority(throttle=, throttle_effective=)`. `vehicle/throttle_effective` absent = player before the 2026-11-08 rebuild.
- **Harness plant constants (2026-11-08, T-HARNESS-PLANT-REFIT-POST-TYRE):** `tests/acc_closedloop_harness.py` — `PointMassPlant(k_throttle 10.1, k_brake 5.0, actuator_lag_s 0.09)`, `FRAME_DT_MEASURED_S 0.035`, `FRAME_DT_PATTERN_ASLEEP (0.034, 0.070)`, `FRAME_DT_AWAKE_S 0.050`, `UNITY_BRAKE_MAP_2026_11_08_DECEL` (linear −5.23·b). How to re-identify after a player change: throttle gain = slope of (unity_time-derived accel + g·sin(grade)) vs `vehicle/throttle_effective` on steady flat frames with a 1-frame lag, pooled over ≥ 5 tracks (3–14 m/s); brake = this tool's per-bin p50 vs input (linear fit); lag = cross-correlation peak of `longitudinal_accel_cmd_raw` → measured accel in frames × median dt; dt = median and the two modes of `vehicle/unity_time` diffs. Then re-pin `TestHarnessCalibration` / `TestRealFramePeriod` from FRESH production recordings (H5 / G2 / H6), keep the old plant under a named constructor for the reproducers anchored to it, and classify every test that moves.
- **Tyre (2026-11-08, T-UNITY-SPEED-SIGNAL-NOISE-5-7MPS):** `wheel_slip_by_speed(speed, forward_slip, throttle=, brake=)` — median |forward slip| (4-wheel mean) per 1 m/s bin from 3 to 16 m/s on steady pedals (throttle < 0.15, brake < 0.1), per-frame sign-flip fraction, `limit_cycle` when any bin with ≥ 60 frames exceeds `SLIP_LIMIT_CYCLE_MEDIAN` 0.10 (legacy single-step player 0.18–0.24 of the 4-wheel mean, 0.41–0.49 per wheel; clean ≤ 0.01). Consumers: lint `wheel_slip_band`, `speed_hold_authority`'s tyre note, analyze §28b "Tyre", `brake_actuator_map.py` slip table, issue `tyre_limit_cycle`, triage `wheelcollider_substep_instability`, layer flag `tyre_limit_cycle`. `vehicle/tyre_substeps` 0 / absent = legacy tyre.
- **Tests:** `tests/test_actuator_map.py` (10), lint tests in `tests/test_philviz_invariant_lint.py` (step WARN / proportional PASS / not-exercised SKIP / real h6 recordings).

### `trajectory/velocity_profiler.py` (module, not a script)
- **Purpose:** the ONE curve-speed owner since 2026-10-18 — 3-pass v(s) over the track geometry (curvature-limited at `trajectory.lateral_accel_budget_g`, backward braking pass, forward acceleration pass), indexed by odometer each frame.
- **Posted limit (2026-11-08, T-LONG-POSTED-LIMIT-NOT-IN-TARGET):** `posted_limits_from_track_config(cfg)` parses `segments[*].speed_limit_mph` (top-level default) into `[{start_m, end_m, v_limit_mps}]` with the same segment walk as the orchestrator's curves loader; `build_profile(..., limits=)` applies v_lim(s) as a Pass 1 ceiling when `VelocityProfilerConfig.posted_limit_ceiling` is True (passes 2–3 then shape the approach to a lower posted segment); `lookup_limit(profile, odometer)` is a step function; `VelocityProfile.v_limit` is the diag array. `tools/analyze/analyze_regime_boundaries.py` carries an older private copy of the same mph parse.
- **Tests:** `tests/test_velocity_profiler.py` (`TestPostedLimitCeiling`: parser walk, hairpin straights 6.706 / arcs untouched, kill-switch bit-identical, brake-limited approach, loop/step lookup, four real tracks unchanged).

### `tools/lane_compliance.py`
- **Purpose:** the LaneCompliance layer (T-CAP-MULTILANE-HIGHWAY Phase 0, 2026-11-08) — `compute_lane_compliance(path)` (GT lane index / centre-offset fields at the car; target = `control/target_lane_index` when present, else the ego lane), `score_lane_compliance(summary)` (None unless the target field exists — the layer is then absent from the score), `format_summary` (analyze §29), `lane_width_from_lines`, `lane_center_offset`, `lateral_rates` (10 Hz grid, 0.5 s smoothing; accel scored, jerk report-only).
- **Run:** `python3 tools/lane_compliance.py <recording.h5>` — one line. Consumers: `drive_summary_core` (layer + `summary["lane_compliance"]`), analyze §29, lint `lane_index_contract`, issues `unintended_lane_crossing` / `lane_change_failed`, triage `lane_compliance_breach`, layer flag `outside_target_lane`.
- **Tests:** `tests/test_lane_compliance.py` (14: synthetic clean / slow / aborted change, crossing, start-up, radar gap, geometry helpers, golden identity + honest report), registry guards, lint / detector / triage tests in their files.

### `tools/longitudinal_delivery.py`

- **Purpose:** Library (no CLI) for the two longitudinal-controller contracts that hid T-ACC-G2-APPROACH-AUTHORITY-UNMASKED for nine months: `idm_delivery()` — while ACC is active and IDM asks ≤ −1.0 m/s², the fraction of the demand the stack delivered (p50), how often it throttled instead, how often `accel_cmd_raw` sat at the overspeed floor (−0.432); `measurement_ratio()` / `mismatch_runs()` — `control/longitudinal_accel_tracking_measured_mps2` (what the accel-tracking PID compared against, recorded since 2026-11-04) vs the unity_time-derived acceleration (the 2026-02-10 cross-filter formula reads ≈ 4.6×); `throttle_into_lead_onsets()`. Threshold −1.0 calibrated on the 2026-11-04 G2 recordings: legacy 0.51 / inner-loop fix 0.56 / both fixes 0.85–0.89 (at −0.5 the uphill speed-hold frames dominate and every arm reads ≈ 0.1).
- **Consumers:** `invariant_lint.check_accel_tracking_measurement` (WARN), `acc_pipeline_analysis.py` card 7, issue types `inner_loop_measurement_mismatch` / `throttle_into_decelerating_lead`, triage pattern `accel_tracking_measurement_mismatch` (severity `measurement`), layer-health flag `throttle_into_lead`.
- **Speed-hold contract (2026-11-07, T-LONG-ARC-SPEED-SHORTFALL):** `speed_hold_authority(speed, target_final, owner, accel_cmd_raw, curvature=, reference_accel=, acc_active=)` — on planner-owned STEADY frames (`speed_owner_binding` in profile / planner / target_limit, not ACC-active, target and κ steady, planner accel ≈ 0) the median `v − target_speed_final` and the dead-zone fraction (frames > 0.1 m/s off target whose `longitudinal_accel_cmd_raw` sits inside the 0.05 m/s² deadband: the outer loop has no authority). Verdicts `ok` / `shortfall` / `not_exercised` / `absent`. Legacy stack 11-07: s_loop −0.08 m/s (40 % dead), hairpin −0.15 (71 %), hill +0.18 (87 %), highway −0.25. Consumers: `invariant_lint.check_speed_hold_authority` (WARN), `analyze_drive_overall.py` §28b "Speed hold" line, issue type `speed_hold_shortfall`, triage pattern `outer_speed_loop_inactive` (severity `control`), layer-health flag `speed_hold_dead_zone`. Harness side: `tests/acc_closedloop_harness.py::run_profile_hold` (constant-drag point mass, no lead) and `tests/test_longitudinal_speed_loop.py`.
- **Posted limit (2026-11-08, T-LONG-POSTED-LIMIT-NOT-IN-TARGET):** `speed_hold_authority(..., speed_limit=vehicle/speed_limit)` measures the hold against min(target_final, posted limit) — the SpeedCompliance scorer's quantity (`limit_bound_frac` in the result; a legacy hairpin file reads p10 −5.37 without the min, −0.17 with it). `posted_limit_unbound(speed, target_final, speed_limit, acc_active=)` — fraction of moving planner frames whose `target_speed_final` exceeds the posted limit by > 0.10 m/s (`POSTED_LIMIT_UNBOUND_TOL_MPS`); verdict `unbound` above 2 % (`POSTED_LIMIT_UNBOUND_WARN_FRAC`; legacy chain 0.39 on hairpin_15, 0.00 elsewhere). `PLANNER_OWNERS` += `posted_limit`. Consumers: lint `posted_limit_in_target`, analyze §28b "Posted limit" line, issue `posted_limit_unbound`, triage `posted_limit_not_in_owner_chain`, layer flag `posted_limit_unbound`.
- **Plant near the limit (2026-11-08, T-UNITY-SPEED-PREVENTION-BAND):** `speed_hold_authority(..., throttle=, throttle_effective=)` JUDGES posted-limit-owned frames when the plant delivers the commanded throttle (`throttle_band_response` not legacy) and reports them as v/limit otherwise (legacy player: Unity's band held 0.975).
- **Tests:** `tests/test_longitudinal_delivery.py` (17), lint / issue-detector / layer-health / triage tests in their files, `tests/test_longitudinal_accel_tracking.py` + `tests/test_longitudinal_speed_loop.py` (controller side), `tests/test_acc_closedloop.py::TestAccelTrackingMeasurement` + `::TestMeasuredJerkCap` + `::TestOuterSpeedLoop` (harness, Unity-like noise, real frame period).

### `tools/analyze/suite_history.py`

- **Purpose:** The suite-level score history. `record` scores a recording (same scorer as `analyze_drive_overall.py`, plus the invariant lint) and appends one row to `data/reports/suite_history.jsonl` — track, family, recorded_at, scorer hash, stack commit, config fingerprint, every layer, comfort metrics in the scorer's frames, experiment arms from the snapshot, contract verdict. `report` compares each track's latest row with the median of its previous 5 rows **on the same scorer hash** (never across a scoring boundary) and flags REGRESSION / LAYER_DROP / IMPROVEMENT / CONTRACT_FAIL / STALE / NO_HISTORY, plus a suite-by-day roll-up (tracks, all-layers-≥ 95 passes, mean, worst layer, e-stops). Writes `data/reports/suite_history_report.json` (PhilViz `/api/dashboards/suite-history`). Exit 2 on any regression-class flag.
- **Why it exists (2026-11-03):** no score history survived before it — `sweep_report.txt` / `acc_sweep_report.txt` are overwritten nightly, the heartbeat files hold one night, the 173 sweep logs carry no score lines, and recordings are pruned after 14 days. The ledger starts with a backfill of the 115 recordings on disk.
- **Use when:** `/sweep`, `/acc-sweep` and `/e2e` call `record` after scoring and `report` before their verdict (so does the nightly PROMPT); after any scorer change run `record --all --rescore` so the history re-bases on the new scorer; `report --family acc` once the scenario suite is too large to read run by run.
- **Run:** `python3 tools/analyze/suite_history.py record --latest-per-track` · `python3 tools/analyze/suite_history.py report --family lateral` · `python3 tools/analyze/suite_history.py epochs`
- **Picker (2026-11-09, T-LINT-INJECTION-ARM):** `--latest-per-track` skips experiment recordings (`invariant_lint.experiment_arm`: steer-injection arm in the snapshot or an `exp_*` overlay) — the 11-08 injection run would otherwise have been highway_65's ledger row; rows carry `arms.steering_injection`. `record <path>` on an explicit experiment file still works and tags the arm.
- **Test:** `pytest tests/test_suite_history.py`

### `tools/analyze/export_mcap.py`

- **Purpose:** Export a recording to MCAP for Foxglove / Rerun (T-PHILVIZ-MCAP-EXPORT — buy the viewer, build the judgment). JSON-schema channels per HDF5 group from a PhilViz allow-list (`DEFAULT_FIELDS`; `--all` for every 1-D dataset), the four decision lanes (`/decisions`: steering_owner · speed_owner · radar_gate · lane_source), the scorer's derived signals (`/derived`, `/derived/labels` from `backend/scoring_frames.py`), invariant-lint findings and issue-detector hits (`/diagnostics/*`), camera JPEGs capped at 2 Hz (`--image-hz`), provenance metadata and the runtime-config attachment; every message stamped on the scorer's clock. `build_channels()` needs no extra package (tested); `write_mcap()` needs `python3 -m pip install mcap` and says so if absent.
- **Use when:** opening a recording for playback / 3D / multi-plot inspection in Foxglove instead of the frozen Flask UI (`/diagnose` Step 4). Layout: `tools/debug_visualizer/foxglove_layout.json` (committed 2026-11-04; Tab panel Overview / Control / ACC; import via Foxglove → Layouts → Import; paths pinned to the exporter by `test_layout_paths_match_exporter` — edit the JSON and re-run the test, or re-export from Foxglove and keep the `_comment`). Budget: hill golden 0.3 s without images, 3.4 s with 118 images.
- **Run:** `python3 tools/analyze/export_mcap.py --latest` · `python3 tools/analyze/export_mcap.py <rec> -o out.mcap --no-images` · served by PhilViz at `/api/recording/<f>/export.mcap` (cached under `data/exports/`, git-ignored).
- **Test:** `pytest tests/test_export_mcap.py` (channel assembly on the hill golden and a synthetic recording, the layout-vs-exporter path check; the MCAP round-trip skips with a reason until `mcap` is installed — `python3 -m pip install --break-system-packages mcap` on the brew Python, done 2026-11-04).

### `tools/debug_visualizer/backend/dashboards.py`

- **Purpose:** Backend parsers for the PhilViz Dashboards page (added 2026-05-02). Reads the same heartbeat/report files the nightly job wrappers consume to compose email subjects (`data/reports/{nightly,sweep,acc_sweep}_status.txt` and `data/reports/{nightly_test,sweep,acc_sweep}_report.txt`) and returns structured JSON for the `/dashboards` mobile-friendly view.
- **Use when:** Imported by `tools/debug_visualizer/server.py`. Read-only; never writes to data/reports.
- **Endpoints:** `GET /api/dashboards/all`, `/api/dashboards/sweep`, `/api/dashboards/acc-sweep`, `/api/dashboards/fix-tests`, `/api/tracks/with-metadata`.

### `tools/analyze/acc_pipeline_analysis.py`

- **Purpose:** ACC pipeline diagnostic CLI. Seven analysis cards: (1) Radar Health, (2) IDM State, (3) Safety Layer, (4) Worst Frames, (5) **Composite ACC Score**, (6) **Brake Actuator Response** (2026-11-04 — the plant's delivered decel per brake input by speed; a STEP RESPONSE verdict means the comfort numbers above are the actuator's, see `brake_actuator_map.py`), (7) **IDM Demand Delivery** (2026-11-04 — delivered/IDM while IDM asks ≤ −1 m/s², throttle-while-braking, overspeed-floor pin, inner-loop measurement ratio; UNDER_DELIVERED on every G2/H5 recording before T-ACC-G2-APPROACH-AUTHORITY-UNMASKED — check it before any TTC verdict) (added 2026-05-05 — Proposal A). Card 5 emits a continuous 0-100 score with three weighted sub-layers (Safety 50%, Tracking 30%, Behavior 20%) alongside the existing PASS/FAIL gate verdicts. Behavior catches longitudinal oscillation, jerk, and bang-bang that gate verdicts miss.
- **Use when:** Invoked by humans for triage of a specific recording (`python3 tools/analyze/acc_pipeline_analysis.py --latest`). Also referenced from `tools/nightly/acc-sweep/PROMPT.md` Step 6 — the nightly agent runs it per scenario to populate the Score column in the email report.
- **Score computation:** `_compute_acc_score(d) -> dict` is a pure function returning structured deductions; `_card5_acc_score(d)` is the human view that prints to stdout. Future callers (PhilViz cards, triage stage B) should import `_compute_acc_score` rather than re-parse text. Score=`None` when ACC ran for fewer than `ACC_SCORE_MIN_ACTIVE_FRAMES = 30` frames (run died too early to score meaningfully).
- **Constants:** all `ACC_SCORE_*` thresholds and weights live in `tools/scoring_registry.py` (single source of truth).
- **Tests:** `tests/test_acc_score.py` (9 tests covering clean run, collision-zero, TTC penalty, oscillation→Behavior, e-stop edge counting, missing-control-fields renorm).
- **Collision + frame changes (2026-09-22, T-ACC-SCORER-COLLISION-BLIND / T-ACC-RADAR-FRAME):** Card 3 prints `Physical Contact: N frame(s)` from `vehicle/lead_collision_detected`, and Card 5 now counts those frames as collisions (`n_collision`, `n_contact_frames` in the score dict) — `ACC_SCORE_COLLISION_FORCES_ZERO` finally fires. The `Collision Frames (distance < 0)` line is kept for schema compatibility but is structurally always 0 (Unity's override clamps the range to 0.1 m). Near-miss (Card 3 and Card 5) is computed on the bumper gap `distance − ACC_RADAR_RANGE_OFFSET_M` (4.43 m; `radar_fwd_distance_m` is centre-to-centre). `tools/drive_summary_core.py` near-miss uses the same offset. **Post-convergence gap RMSE vs IDM equilibrium (2026-09-26, T-ACC-RMSE-GATE):** Card 2 prints `Post-conv RMSE vs EQ` — RMSE of (gap − `acc_idm_equilibrium_gap_m`) from the first ACC frame within max(2 m, 20 %) of equilibrium, gated at `ACC_GAP_RMSE_POST_CONV_GATE_M` (10 m) — plus the standing bias (gap − EQ) and EQ/s*. `compute_post_convergence_gap(d)` is the pure function; the score dict carries it under `post_convergence_gap` (informational, not in the composite). The legacy whole-run `Gap Error RMSE` vs s* stays printed for continuity but is not a scenario gate. Frame is era-aware: `recording_provenance.radar_range_offset_m` (0 for pre-09-22 files) → correction = `ACC_RADAR_RANGE_OFFSET_M − offset_recorded` (the recorded `radar_fwd_distance_m` is the sensor's filtered gap AFTER the offset, orchestrator.py:9760). E-stop events exclude `EMERGENCY_BRAKE` frames (B1 reflex, not e-stops); near-miss excludes standstill (speed < 0.5). Historical G2/G1/H5 composites re-score to 0 — see `tools/nightly/acc-sweep/PROMPT.md` § Scoring changes.

### `tools/debug_visualizer/backend/skills_runner.py`

- **Purpose:** Backend module for the PhilViz Skills page (added 2026-05-02). Discovers slash commands from `.claude/commands/*.md`, spawns `claude -p` subprocesses, buffers their output line-by-line keyed by `job_id`, and supports cancel via SIGTERM. Subprocesses are detached from the HTTP connection so mobile users can disconnect/reconnect without killing in-flight skills.
- **Use when:** Imported by `tools/debug_visualizer/server.py`. Not invoked directly. Hot-path used by `/api/skills/{list,run,jobs,stream/<id>,cancel/<id>}`.
- **MCP/auth:** spawns claude-p with `--strict-mcp-config --mcp-config '{"mcpServers":{}}' --permission-mode bypassPermissions --no-session-persistence` (matches nightly wrapper pattern). Hardcoded budget cap `$5.00`. Sets `AV_NIGHTLY_RUN=1` so hardware-sensitive tests self-skip.
- **Storage:** in-process job dict, `MAX_BUFFER_LINES=5000` per job. No persistence across server restarts (acceptable for V1).
- **Model (2026-09-25):** `claude -p --model claude-sonnet-5` (was `claude-sonnet-4-6`). Budget and wall-clock caps unchanged. Rationale: September's costly errors were judgement errors (H8 mis-gated twice on a rule already in memory; an 11-night 'classifier cluster' built without checking reject reasons; the `Proceed?` loop), which a stronger model addresses; cost is bounded by `--max-budget-usd`. Plan: watch two nights for budget-cap hits, then consider `claude-opus-5` for acc-sweep only (raise its cap to $15 if needed).

### `tools/sideslip_plant_fit.py` — the harness plant WITH sideslip dynamics (added 2026-11-13, T-LMPC-COURSE-STATE-WITH-EXPLICIT-DAMPING 1a)

### tools/gt_path_curvature_replay.py — Unity's GT path curvature, offline (2026-11-13, T-GT-PATH-CURVATURE-GRADE-ARTEFACT)
- Rebuilds a track's 3-D centre-line as `TrackBuilder.cs` does (straights, arcs, cosine-eased grade transitions, 1 m) and evaluates
  `GroundTruthReporter.GetPathCurvature` two ways: `legacy_3d` (Vector3.Angle of 3-D directions — a grade ramp's pitch change reads as curvature: hill
  −0.0177 at every grade boundary) and `horizontal` (the plan-view formula of the 2026-11-13 player). Flat tracks are identical to 1e-14.
- `python3 tools/gt_path_curvature_replay.py tracks/hill_highway.yml` (per-boundary extremes) · `--identity tracks/*.yml` (max |Δκ| per track).
- Pinned by `tests/test_gt_path_curvature_formula.py`; the lint `gt_curvature_vs_map` reads the recorded arm `vehicle/path_curvature_horizontal_projection`.

### tools/gt_station_replay.py — Unity's GT STATION, offline (2026-11-16, T-TRAFFIC-STATION-QUANTISED-1M)
- Rebuilds the centre-line and evaluates the station of a world position two ways: `nearest_vertex` (the legacy `FindClosestPointOnOval`: the station of
  the nearest pre-sampled path point — 1 m, 0.5 m on hairpin_15) and `segment_projection` (`TrackPath.ProjectToDistance`: the plan-view foot on the
  polyline segment). The Python twin of the C#; pinned by `tests/test_gt_station_projection.py` (geometry + source-text pins on both arms).
- `python3 tools/gt_station_replay.py <rec>` (ego: legacy replay vs recorded road heading, the heading sawtooth per constant-κ stretch) ·
  `--traffic <rec>` (per gap series: residual vs the integral of its closing speed, share of frames stepping one spacing, reactive-actor |Δaccel| p95) ·
  `--sweep tracks/*.yml` (per-arc heading residual by station mode and half-window).
- Reading it: a gap residual ≈ 0.41 × spacing (= spacing/√6, two quantised ends) is the nearest-vertex station; < 0.08 is continuous. On an arc the vertex
  stations are cumulative CHORDS — never test "the station is a whole multiple of the spacing"; test whether it HELD (`station_hold_frac`).
- `plan_view_excess_m(track_id, station)` (import): the 3-D path length minus the plan-view length up to a station, from the rebuilt samples — what a
  3-D GT station must lose before it is compared with the map odometer (lint `map_odometer_vs_gt` anchors its direct comparison with it; 0 on a flat track).
- **Launcher flags (one player serves both arms of every A/B; the two station flags default to the legacy `false`; typed visuals (since 2026-11-18) and the ride-height start pose (since 2026-11-23) default to `true` in the launcher — the player's own defaults are still `false`, so pass `--traffic-vehicle-typed-visuals false` for the box arm and `--spawn-at-ride-height false` for the legacy start pose):** `./start_av_stack.sh
  --gt-traffic-station-continuous true|false` (both ends of every traffic gap), `--gt-ego-station-continuous true|false` (the ego road frame: heading,
  at-car κ, lane positions), `--traffic-vehicle-typed-visuals true|false` (traffic actors drawn as sedan / wagon / suv / van / pickup instead of the white
  box; per-actor `vehicle_type` in the track YAML; visual only — collider and radar box unchanged). Recorded arms `vehicle/gt_station_projection_traffic`,
  `vehicle/gt_station_projection_ego`, `vehicle/traffic_vehicle_typed_visuals` (absent = a pre-2026-11-16 player).
  `--start-distance <m>` / `--start-t <0..1>` / `--start-random true` move the START in the Unity player; the stack seeds its odometer from Unity's first-frame
  station (`trajectory.map_odometer_seed_source: gt_station_first_frame`, kill `config/exp_ab_map_odometer_seed_track_yaml.yaml` = the track YAML's
  `start_distance` whatever the launcher said — a moved start then runs every map lookup offset by the move; lint `map_odometer_vs_gt` names the seed).
  Since 2026-11-25 evening the launcher hands the same option to the stack (it moves nothing there): a launch that MOVES the start from the track YAML's
  `start_distance` / `start_t` writes snapshot `track.start_position_source: launch_option` and the recording is an EXPERIMENT
  (`start_override:start_position`) — never the track's nightly sample. An option that repeats the file's own value changes nothing. A run made before
  that evening with a moved start carries no key (the pool held none on 11-25).
  `--spawn-at-ride-height true|false` (launcher default `true` since 2026-11-23: the chassis is placed at the suspension's rest clearance,
  `CarController.PlaceAtRideHeight`; `false` = the legacy start pose, which puts the rigidbody origin ON the road point and embeds the chassis box
  0.50 m in the road mesh. `start_ground_truth.sh` launches the player itself and passes no flag — a ground-truth-follower run is still on the
  legacy pose; read the recorded arm). Recorded:
  `vehicle/spawn_at_ride_height` (1 only when the placement was APPLIED) and `vehicle/chassis_collision_impulse_max_ns` (the run's largest
  chassis-vs-world contact impulse so far; absent / NaN = a pre-2026-11-22 player). Lint `spawn_chassis_impulse` judges the first second: WARN > 150 N·s,
  FAIL > 1,500 N·s (Δv 0.1 / 1 m/s on 1500 kg).
- **Rolling start (2026-11-25, T-CAP-ROLLING-START; needs a player built from that day's C#):** a track YAML's `ego_initial_speed_mps: <m/s>` starts
  the drive at speed; `--ego-initial-speed <m/s>` (passed through to `av_stack/orchestrator.py`; `0` = standing) replaces the YAML's value for one run.
  The velocity is NOT set at spawn — Unity is parked through the ~29 s model load. The stack asks once it is ready to steer
  (`AVStack._request_rolling_start`: every command carries `rolling_start_speed_mps`), Unity applies it once (`CarController.StartRolling`: velocity,
  wheel speed, parking brake off, traffic actors started) and reports the applied speed per frame. Recorded: `vehicle/ego_initial_speed_mps`
  (0 = a standing start; absent = a player without the field) and snapshot `track.ego_initial_speed_mps` (+ `track.ego_initial_speed_source:
  launch_option` when the option CHANGED the scenario's value). **A launch-overridden start is an EXPERIMENT recording** (lint header
  `EXPERIMENT=start_override:ego_initial_speed`): every freshest-per-track picker and the suite ledger reject it, so an A/B arm never becomes a
  track's nightly sample; `lane_change_scenario_gate.py <recording>` still judges a named file. No track declares a rolling start.
- **Lint check added 2026-12-01 (44 checks): `pose_clock_physics_step`** (T-LC-OVERHEAD-RULER-POSE-CLOCK) — a recorded pose is on a clock the stamp
  can recover. `vehicle/unity_time` is the render frame's `Time.time`; the pose is the car's rigidbody at the last 20 ms physics step, up to 20 ms
  older by an amount that changes every frame, and a rate formed from the pose against the stamp differentiates that beat. Three outcomes. The pose
  **advances in whole physics steps on the stamp's grid** (distance per frame a whole number of steps to p95 ≤ 0.15, and the step index recovered
  from the stamp reproduces that number on ≥ 0.98 of the intervals) → PASS, and the scorer re-times the car (`tools/pose_clock.py`, switch
  `scoring_registry.POSE_RATE_TIME_BASE = "physics_step"`, kill `"render_stamp"`). The pose **follows its stamp** (distance = speed × the stamp
  interval to p95 ≤ 0.15 steps: a harness, an interpolated rigidbody) → PASS, rates stay on the stamp. On **neither** → WARN, naming the writer (the
  player's Fixed Timestep, the rigidbody's interpolation, the stamp field). SKIP without `vehicle/position` / speed / clock, or under 50 frames above
  2 m/s. The detail names the clock the scorer used, the pose age and the edge frames placed by distance. Replayed over the pool on the day it landed
  (548 recordings with the twelve O2 gate runs): 545 PASS on the physics grid — agreement 1.0000 on every one, stamp residual p95 0.65–0.81 steps —
  2 SKIP (too few moving frames), 1 unreadable file; none follows its stamp, none WARNs. NOT covered: the WARN branch has no pool instance (synthetic
  negative controls only: a grid half a step off, a 10 ms grid); a lane change later than ≈ 80 s into a run, where the stamp's float32 edge band
  matters, exists only as a synthetic test.
- **`tools/pose_clock.py` (added 2026-12-01)** — the clock a Unity pose belongs on. A library, no CLI: `pose_clock(f)` → the resolved clock
  (`physics_step` / `render_stamp`), its reason and its evidence; `pose_window(clock, t, x, a, b)` → the car's samples of one window on that clock
  (two frames inside one physics step are one sample). Consumers: `tools/lane_compliance.py` (lateral accel during a change),
  `tools/lane_change_analysis.tracking_overhead` (car p95 and ρ measured — the commanded PATH stays on the stamp), PhilViz (`scoring_frames.resolve`
  → `pose_rate_clock`), and the detail of three `lane_change_scenario_gate.py` checks. Tests: `tests/test_pose_clock.py` (16: the window that missed
  the O2 gate as a stored fixture, the on-path oracle, the stamp-edge cases on a synthetic late-run cadence, the kill-switch bit-for-bit).
- **Lint check added 2026-11-30 (43 checks): `standstill_creep`** (T-ACC-STANDSTILL-GAP-CREEP) — a car that has stopped behind a stopped lead stays
  where it stopped. Per STAND — from the frame the car is first at rest (< 0.05 m/s) behind a radar target that is standing, until that target
  moves or is lost for 0.5 s — the largest distance from that first-rest position, on `vehicle/position` (never the radar gap: a standing gap reads
  ± 0.15 m). The target's speed is `vehicle/radar_fwd_target_speed_mps` (standing = under 0.05 m/s; the field reads 0.000) and, on a player before
  2026-11-12, max(0, speed − range rate) with a 0.3 m/s bar (range rate is + closing; that estimate carries up to 0.36 m/s of noise). WARN > 0.05 m;
  PASS otherwise; SKIP when no stand lasts 3 s after t = 5 s (the launch, and a stop-and-go lead's zero-crossing: H5 and C2 are SKIPs). The detail
  names the stands, the movement and its direction, the hops (rest → moving edges), the peak speed and the first-rest gap. Calibration: 0.002–0.004 m
  on `acc.standstill_launch_mode: idm_admission` (C5 and G2, both cadence regimes, plus the first two nightly samples), 0.62 / 1.02 m (C5) and
  0.12–0.42 m (G2) on the legacy arm. Replayed over the pool on the day it landed: every legacy-arm G2 sample on the current player WARNs, both
  `idm_admission` samples PASS, everything else SKIPs. It applies to G2 and C5 today. NOT covered: one admitted closing-up from a first rest beyond
  the admission gap would read WARN (read the hops and the first-rest gap; it has not occurred — the car stops once at 2.4–2.95 m); a lead that
  drives away is the harness's case (`tests/test_acc_closedloop.py`), not this check's. `standstill_rollback` reads BACKWARD travel over the whole
  run and cannot see a forward creep.
- **Lint check added 2026-11-29 (42 checks): `stale_speed_hold_binding`** (T-LC-STALE-HOLD-DURING-CHANGE) — the stale-perception speed hold does
  not own the speed target while the car steers on the lane model. After `stale_speed_hold_frames` (3) stale frames the governor's track limit is
  min(target, MEASURED speed): a target that follows the car, outside the owner chain (`speed_owner_binding` reads `target_limit` / `planner`).
  WARN when the governor's target (`trajectory/diag_speed_horizon_guardrail_target_speed_after_mps`) sits on `vehicle/speed` (± 0.02 m/s) and > 0.3 m/s
  under `control/target_speed_raw`, after a stale run of that length, on > 5 % of planner-owned frames (t > 10 s, ACC inactive) whose
  `control/lane_reference_source` is the lane model or a lane-change path; PASS otherwise (binding with a PERCEPTION reference is the blind-speed
  guard and is reported, not warned); SKIP under 40 planner-owned frames (a following run). Read it before `speed_hold_authority` and before any
  SpeedCompliance verdict on a multi-lane road. Arm key `trajectory.speed_governor.stale_speed_hold_mode` (`reference_aware` = hold only when the reference is
  perception, the DEFAULT since 2026-11-29; `always` = legacy): kill-switch arms `config/exp_ab_stale_speed_hold_always.yaml` and, for the I-79
  corridor scenarios (a `--config` replaces the scenario's own overlay), `config/exp_ab_stale_speed_hold_always_acc_corridor.yaml`.
  Replayed over the pool on the day it landed: WARN on the corridor's passing-lane runs only (C1's nightly sample, both C4 confirming runs).
- **Lint check added 2026-11-25 (41 checks): `rolling_start_speed`** — a declared rolling start was applied and frame 0 is at that speed. PASS: a
  standing start (none declared, none applied), or |first recorded speed − declared| ≤ 0.25 m/s; WARN > 0.25; FAIL > 1.0 (the brake's 5 m/s² for one 50 ms frame / for the 0.2 s to the first
  steering command — coasting loses 0.06 m/s², so the error shows a brake, not an unsteered roll), or declared and never
  applied (pre-rebuild player / handshake timeout — the stack seeded its speed filter for a car that started at rest), or applied and not declared,
  or applied after frame 0, or two values of the one speed; SKIP on a standing start from a player without the field.
- **Lint rules changed 2026-11-23 (40 checks, none added; T-LINT-TRACK-END-ODOMETER-ONLY):** `track_end_reach` judges the WORSE of two stations — the
  stack's odometer against the path's PLAN-VIEW length and Unity's `vehicle/gt_station_m` against its 3-D length (it read the odometer alone, against
  the 3-D length). FAIL: either station at / past the end, or a `geometry`-mode run that `gt_boundaries_corrupt` ended while lookahead ground truth lay
  past the last sample ("the geometry stop did not end this run"); WARN: lookahead past the end; a station more than 3 m behind Unity's names the
  odometer as the writer. Without a recorded GT station the odometer is judged alone. `map_odometer_vs_gt` reports `first_m` / `drift_m` on the direct
  reading and names the SEED (not the integrator) when the offset is whole on the first moving frame.
- **Lint check added 2026-11-22 (39 checks): `spawn_chassis_impulse`** (T-UNITY-SPAWN-ON-ARC) — the largest chassis-vs-world contact impulse in the
  first second of the run: WARN > 150 N·s, FAIL > 1,500 N·s, SKIP on a pre-2026-11-22 player (field absent). A FAIL is the START POSE (the chassis
  box ejected from the road mesh), never the controller; the detail names the arm (`vehicle/spawn_at_ride_height`). Same day,
  `at_car_pair_convention` gained a SKIP: a weak NEGATIVE correlation whose two fields agree to ≤ 10 mm (p95 |a + b|) is "NOT MEASURABLE" — the
  lane is held too tightly to correlate (T-LINT-AT-CAR-PAIR-NOISE-FLOOR). Since 2026-11-29 a POSITIVE correlation is checked against its own
  model too: it is SKIP ("neither convention explains the pair") when the fields agree to ≤ 10 mm and the cross-track (p95 |b|) is under twice
  the smaller residual of the two conventions — a car standing most of the run is ONE sample at a sub-millimetre offset, and its
  correlation has an arbitrary sign. A flipped writer leaves |a − b| at the noise and still FAILs.
- **Lint check added 2026-11-17 (33 checks): `perception_lines_vs_gt_lane`** (T-METRIC-PERCEPTION-STABILITY-FRAME) — on straight (|κ| < 0.002), non-manoeuvre frames, the
  median (perceived − GT) lane centre and width: PASS within 0.15 m / 0.30 m; PASS "labelled not-the-GT-lane" on a > 2-lane road; PASS "labelled width-scale" when the centre
  agrees and the width does not (T-PERC-LANE-WIDTH-ON-GRADE); WARN on a centre offset on a ≤ 2-lane road; SKIP without both line pairs or 50 straight frames. Read it before
  the Perception stability number. `analyze_drive_overall.py` §6 gained "Stability reference:" (the frame that scored, centre / width σ, bias and RMS vs GT — report-only).
- **Lint check added 2026-11-16 (32 checks): `gt_station_quantisation`** — the arm label agrees with the data: arm 1 with a sample-spacing staircase =
  FAIL (the writer named: `TryGetRoadFrameMetricsAtWorldPosition` for traffic, `GetRoadFrameMetrics` for the ego), arm 0 / absent with a staircase = PASS
  labelled "legacy", arm 0 / absent with continuous data = WARN (the arm is not reaching the recording). The shared reading
  `invariant_lint.gt_station_quantisation(f)` also feeds `lane_change_scenario_gate.py` ("gap station:" line) and analyze §29 ("GT station:" line).
  `map_odometer_vs_gt` gained a direct reading (`control/velocity_profile_station_m − vehicle/gt_station_m`, first lap) that judges tracks with no κ step
  instead of SKIP; its bars widen by half a spacing against a nearest-vertex station.

- **Lint check added 2026-11-14 (T-CAP-MULTILANE-HIGHWAY Phase 4; 29 checks): `lane_traffic_vs_radar`** — on frames where the forward radar holds an accepted lead,
  the ground-truth lane-traffic table's leader in the radar's lane (`vehicle/lane_traffic_leader_gap_m` − 4.43) must match the radar's gap within 2 m and its speed
  within 1 m/s (WARN above 5 % of frames; SKIP without the table — a pre-rebuild player — or without an accepted lead). The radar's lane index is −1 on every
  player; the lint derives it from `vehicle/radar_fwd_target_lane_offset_m`. PhilViz issue `lane_traffic_radar_disagree`, pattern `lane_traffic_table_vs_radar`,
  flag `lane_traffic_disagree`. Same day: `lane_change_decision_contract`'s duration rule = the planner's in-lane time (0.58·T ≤ max_duration_s), the budget
  rule tolerates 0.05 m/s²; scorer switch `LANE_TIME_IN_TARGET_EXCLUDES_MANOEUVRE` (successful changes leave the time-in-target fraction; PhilViz parity carries it).
  Scenarios `highway_3lane_l3_abort_accelerating_follower` / `_l4_stay_when_unsafe` / `_l5_pass_and_return` (`.claude/docs/scenario_registry.md`).
  Scorer (same day): `LANE_CHANGE_ABORT_SCORING: justified_unpenalised` (an abort recorded as `aborted_follower` / `aborted_leader` is unpenalised and its return to the
  origin lane is not a change), the comfort term differentiates the car's road-frame offset (not the cross-track to the target lane, which jumps at an abort's revert);
  `tracking_overhead` reports recording-relative time and skips windows < 2 s.
- **Lane-change tracking overhead measured per change (2026-11-13 evening, T-LANE-CHANGE-OVERHEAD-REIDENTIFY):** `tools/lane_change_analysis.tracking_overhead(f)` —
  over the `changing` frames, car lateral-accel p95 (`vehicle/road_frame_lateral_offset`) vs the commanded path's (offset − `control/lane_reference_cross_track_m`),
  both on `lane_compliance.lateral_rates`' 10 Hz grid → ρ_measured = car/path − 1 against the planner's `tracking_overhead_ratio` and a_rem = 5.7735·w/T²·(1 + ρ).
  analyze §29 prints a "measured overhead" line per change; lint `lane_change_decision_contract` WARNs when the car's p95 exceeds a_rem (the reserve failed) or
  ρ_measured > ρ_planner + 0.10 (under-reserved); PhilViz issue `lane_change_budget_exceeded` / `lane_change_reserve_under_identified`, triage pattern
  `lane_change_reserve_under_identified`, layer-health flag `lane_change_over_budget`. The window definition moves ρ by ±0.1 — quote it with the number.
- **Design speed of a change (2026-11-26, T-LC-DESIGN-SPEED-RAMPING):** `tracking_overhead(f)` also returns per change `length_m`, `design_speed_mps`
  (length ÷ duration — the speed the planner sized the path for), `v_max_mps`, `speed_over_design` and `outran_design_speed` (ratio > 1 + `DESIGN_SPEED_OVERRUN_TOL`
  0.05). a_rem assumes the path is driven AT its design speed; a path in distance asks for accel ∝ v², so a car that outruns it is over the budget by construction and
  ρ is not the cause. `python3 -m tools.lane_change_analysis <rec>` prints "path L m in T s → design speed …; car max … = r × design" under each "measured overhead"
  line. Lint `lane_change_decision_contract`: on an over-budget / under-reserved change that was outrun, the remedy names `behavior.lane_change.free_flow_speed_source`
  instead of "re-identify ρ"; an outrun change INSIDE the budget is its own WARN. Pool replay 11-26: 175 changes on 75 recordings, median 1.000, 173 ≤ 1.002, the two
  above 1.05 both from the evening of 11-12; the 11-25 21:36 corridor probe reads 1.35. Status values and the PhilViz consumers are unchanged.
  **Whose item an overrun is** (same day, evening): `outran_cause` per change, from `target_over_design` = max `control/target_speed_final` over the change ÷ the design
  speed. The overrun splits into what the car was TOLD (target ÷ design − 1) and what it added above its own target (car ÷ design − max(target ÷ design, 1)); the larger
  share is named — `sizing_input` (read `free_flow_speed_source`), `speed_overshoot` (the speed loop: lint `speed_hold_authority`, T-LONG-LAUNCH-OVERSHOOT) or
  `unattributed` (no target field). The standalone lint WARN fires only for `sizing_input` / `unattributed`; a `speed_overshoot` is named in the PASS line and in the
  tool's "car max … ; target max …" line. Why: the first rule blamed the free-flow speed for ANY overrun, and on the fixed 11-26 14:44 corridor return it warned on a
  car at 12.72 m/s whose target and design speed were both 12.0. Replay: the three legacy-arm corridor changes read target 1.06 / 1.26 / 1.35 × → still WARN; the pool's
  two 11-12 overruns read target 1.057 × → still WARN; 0 of 175 pool changes are a `speed_overshoot`, so no pool verdict moved.
  The planner's free-flow speed: `control/speed_governor.free_flow_target_speed` (target ∧ BASE profile at the car ∧ posted limit — no lead, no ramp, no stale hold),
  selected by `behavior.lane_change.free_flow_speed` in the orchestrator and in `tests/lane_change_harness.py` alike; kill `config/exp_ab_lane_change_free_flow_governor_reference.yaml`.
  `check_config_regression.py` lists `free_flow_speed_source` as scoring-critical (category `lane_change`).
- **In-lane time of a commit (2026-11-26, T-LC-IN-LANE-FRACTION):** `decision_contract(f)` replays the planner's in-time guard per commit —
  in-lane fraction × path length ÷ commit speed ≤ `max_duration_s` (+ `IN_LANE_TIME_TOL_S` 0.02) — and adds `in_lane_time_s`, `in_lane_fraction`, `speed_mps`,
  `lane_width_m` to each commit event and `in_lane_fraction_source` to the result. The fraction is the one the RECORDING's planner used:
  `in_lane_fraction_of(f, lane_width_m)` reads `behavior.lane_change.in_lane_fraction_source` from the config snapshot and calls the planner's own
  `behavior.lane_change.in_lane_path_fraction` — `lane_geometry` = `av_stack.lane_change_reference.in_lane_fraction(lane width, safety.car_width)`
  (0.649 on a 3.6 m lane with the 1.9 m body; the scorer's 0.9 m half-body gives 0.641), `legacy_constant` = 0.58; a snapshot WITHOUT the key predates the switch and
  reads the constant. A violation ("in-lane time … > max_duration_s") is a lint `lane_change_decision_contract` WARN. Pool replay 11-26: 215 commits on 86
  recordings, all `legacy_constant`, 0 violations, in-lane time median 3.80 s, max 5.52 s. Kill `config/exp_ab_lane_change_in_lane_fraction_legacy.yaml`;
  `check_config_regression.py` lists `in_lane_fraction_source` as scoring-critical. What the rule does NOT read: the speed after the commit — a change committed
  behind a lead that then brakes passes this check and can still be in lane late (T-LC-IN-TIME-BRAKING-LEAD, open; strict-xfail reproducer in
  `tests/test_lane_change_behavior.py`).
- **Lint check added 2026-11-13 evening (T-MAP-ODOMETER-LEADS-GT; 28 checks): `map_odometer_vs_gt`** — at every κ step of the camera writer's map κ
  (`control/curvature_map_abs`, on the odometer's station) the odometer's station where the recorded GT κ crosses the step's half level minus the map step's
  station (+ = the odometer runs AHEAD of the truth). The legacy integrator summed the CAR's path length while the map's stations are the centreline's:
  (1 + κ·e) per centreline metre at e = +1.8 m → hill +0.2 / +2.5 / +2.9 / +5.6 m, s_loop −4.2, mixed −3.1 (WARN, "known" on the legacy arm); on the corrected arm
  (`trajectory.map_odometer_lane_offset_correction: true`, fields `control/track_odometer_raw_m` / `map_odometer_correction_m`) WARN > 1 m, FAIL > 3 m. Shared
  `map_odometer_offsets(f)` feeds the PhilViz issue `map_odometer_misaligned`, triage metric `map_odometer_max_abs_offset_m` / pattern `map_odometer_leads_gt`,
  layer-health flag `map_odometer_misaligned` and analyze §24's "Map odometer vs GT" line. Offline replay of the integrator: scratch `od_replay.py` (2026-11-13).
- **Lint `lmpc_heading_lead` extended 2026-11-13 evening (stage 1c of T-LMPC-COURSE-STATE-WITH-EXPLICIT-DAMPING; still 27 checks):** one shared
  `heading_lead_analysis(f)` feeds the lint, the PhilViz issue `lmpc_heading_lead_opposes_presteer`, the triage metrics `lmpc_heading_lead_*` / pattern
  `lmpc_heading_lead_fights_preview`, the layer-health flag `lmpc_lead_presteer_conflict`, `tools/lmpc_plant_gain.py` (`heading_lead_reference`,
  `heading_lead_presteer_conflict_frames`) and analyze §26. Three agreements on a `course_yaw_lead` recording: (i) the lead's MEAN on settled LMPC arcs
  (±0.10°, WARN); (ii) in the 1.5 s before a map-κ step the lead must not oppose the upcoming turn above 0.30° on more than 5 frames (WARN — the at-car
  reference read the QP's pre-steer as a heading-error rate: 24 + 27 frames at −1.5…−2.9° on the 11-13 14:08 hill run); (iii) on the `path_extrapolated`
  arm the recorded `control/mpc_heading_lead_kappa_bar` must equal the recording's own signed κ_ref at the car (`control/mpc_kappa_ref` negated: the QP's map +
  path κ on the stack's odometer; GT + path when absent) averaged over the next v·T (FAIL when > 0.5 % of LMPC frames have |Δ| > 0.5·max|κ| + 2e-4 = the writer
  stopped reading the horizon; the GT's chord ramps ±1.5 m and its arc exits sit 3–4 m after the map's, so the GT is not the writer's series). New arm key `trajectory.mpc.mpc_heading_lead_reference`.
- **Lint checks added 2026-11-13 PM (`tools/debug_visualizer/backend/invariant_lint.py`, 27 checks):** `lmpc_heading_lead` (course_yaw_lead only: the MEAN lead term on
  settled LMPC arcs within ±0.1°) and `gt_curvature_vs_map` (GRADE windows where `ground_truth/path_curvature` reads |κ| > 0.004 while the map reads 0: WARN on the legacy 3-D player,
  FAIL on the plan-view player; arc-boundary windows are information). `python3 tools/analyze/lint_recording_invariants.py <rec>` prints both.
- **Model location (2026-11-13 PM):** the bicycle itself (`BicycleConstants`, `bicycle_step`, `model_lead`, `SideslipLead` — T(v), the lead the LMPC's
  `course_yaw_lead` heading state applies) lives in `control/sideslip_plant.py`; this tool keeps the identification (`unity_lead`, `fit_iz`, the CLI) and imports it.
- **Use when:** a lateral design question involves the body heading vs the course, the sideslip transient, or the loop's damping (journal #74 —
  things the kinematic harness plant cannot show: its heading IS its course). The module holds ONE 2-DOF linear bicycle with EFFECTIVE constants
  pinned by Unity's two facts (steer-to-yaw wheelbase 3.60 speed-independent → neutral steer; β_ss/κ = 1.714 − 0.02239·v² → l_r 1.714, C_r 35.1 k,
  C_f 31.9 kN/rad) and Iz_eff 4000 fitted on the slip's LEAD over the car's curvature (`python3 tools/sideslip_plant_fit.py <recs…>` prints Unity's
  lead per recording — 0.37–0.43 s at 12 m/s, ≈ 0 at 5 — and the model's per Iz). `tests/test_lateral_sign_contract.DynamicBicyclePlant` and
  `run_closed_loop(..., plant="dynamic")` / `lane_change_harness.run_scenario(..., plant="dynamic")` drive the production controller on it with the
  LMPC heading state formed by the orchestrator's own helper (course | body | body_minus_slow_slip). The config's `mpc_vehicle_*` / `mpc_tire_*`
  constants are the OLD tyre's sysid (β_ss/κ 1.125 − 0.0104·v², L_eff 2.5 → 4.5) and do not describe this car. Re-fit after any tyre / mass change.

### `tools/lmpc_heading_slip_model.py` — steady-sideslip identification and heading-state replay (added 2026-11-11)

- **Use when:** the LMPC's heading state looks wrong after a tight-arc exit, or after any Unity tyre / mass / stiffness change (the constants are
  this player's). `python3 tools/lmpc_heading_slip_model.py fit <recs…>` fits β_ss = κ·(a − b·v²) on the settled constant-κ arcs — since
  2026-11-13 in y = β/κ space (`--space ratio`, one equal-weight point per arc, the quantity the helper multiplies κ by; 17 arcs incl. the ACC
  scenarios' 49-s 15.0 m/s arcs: a 1.714 m, b 0.02239 s², y rms 0.070 m, tangent speed 8.7 m/s) and prints per-arc residuals in degrees AND as
  the ratio β/pred (`--space beta` = the 2026-11-11 regression of β itself: a 1.647 / b 0.02034, rms 0.22° — but every LMPC-driven arc 12–28 %
  short in the ratio; T-LMPC-SLIP-MODEL-REFIT-HIGH-SPEED). Lane-change windows are validation data (κ_car/κ_path 1.26, β lags κ_path 0.2 s); `replay <rec>` runs the legacy filter (LP of the whole
  slip) and the κ-scheduled model on the recording and reports the heading-state error after each arc exit and on each settled arc, plus the
  fast part's correlation with ė (the yaw lead must survive). Config: `trajectory.mpc.mpc_heading_slip_steady_model` + `_a_m` / `_b_s2`.
  **2026-11-13:** `replay <rec> [--source road_gt|reference]` schedules β_ss on the road's κ alone or on road + the lane-change path's κ
  (`control/lane_change_curvature_ref`; `mpc_heading_slip_curvature_source`) and prints the lane-change arcs (`path_arc_slip`; the CLI crashed on them until 2026-11-13 — `main()` iterated the list as a model): the per-window fit of
  (a − b·v²) from β vs κ_path against the model's (the 11-12 gate: 1.35× at 14.5 m/s → "HIGH-SPEED RESIDUAL", T-LMPC-SLIP-MODEL-REFIT-HIGH-SPEED) and the
  heading-state residual p95 under both sources. A recording without a lane change prints no arcs and replays identically under both sources.
- **Consumers:** `tools/lmpc_plant_gain.py::arc_exit_state_errors`, lint `lmpc_heading_source` (arc-exit clause), analyze §26, PhilViz issue
  `lmpc_heading_arc_exit_memory` / triage `lmpc_heading_slip_memory` / flag.

### `tools/regime_transitions.py` — regime crossfade windows and their partner (added 2026-11-11)

- **Use when:** a launch or a regime hand-off shows a steering step that neither party commanded (T-LAUNCH-LOW-SPEED-WRITER-PERCEPTION-REFERENCE).
  `python3 tools/regime_transitions.py <rec.h5>` lists every blend window (`regime_blend_weight` < 1): from/to regime, the OUTGOING command (the
  frame before the window), the partner the crossfade blended from (`control/regime_blend_partner_cmd` / `_source`; on files before 2026-11-11 PM
  the partner is estimated from the PP pipeline's final command), the incoming controller's own command and the command sent. Exit 1 when a window's
  partner sits more than 0.05 from the outgoing command (a third controller's reference entered the hand-off — legacy `pp_pipeline` arm).
- **Consumers:** lint `regime_transition_partner` (WARN-class), analyze §25 "Regime transitions", PhilViz issue `regime_transition_injection` /
  triage `regime_blend_partner_mismatch` / layer-health flag — one helper, `transition_windows(f)`.
- **Hand-off lead (2026-11-11 PM, T-REGIME-PREVIEW-HANDOFF-TOO-EARLY):** every Stanley window also reports `lead_s` (window end → the first tight
  arc, κ ≥ 0.015 at the car, within that Stanley stretch), `straight_hold_s` and `straight_hold_rms_m` (Stanley on κ < 0.005 before the arc).
  Lint `regime_handoff_lead` WARNs above 3 s or 0.05 m rms (the legacy guard: mixed 6.5 s, rms 0.10); PhilViz issue / triage / flag
  `regime_handoff_too_early`.

### `tools/cadence_pattern.py` — the regular-50 ms fraction beside the median dt (added 2026-11-24)

- **Purpose:** ONE definition of a recording's cadence PATTERN on the scorer's clock: the share of frame intervals in 47–53 ms (equal, to
  0.01, to the share of control frames that consumed exactly three render frames), the median and mean interval, the render rate
  (`vehicle/unity_frame_count` over `vehicle/unity_time`) with its state (`vsync-locked` ≥ 58.6 Hz, else `free-running`) and the 2 / 3 / 4
  render-frame split. Labels: `asleep` (median under the window), `awake-mixed`, `awake-regular` (fraction ≥ 0.80), `slow`, `unknown`.
- **Use when:** quoting a lateral Control / oscillation number, or certifying "both cadence regimes" — a 50.0 ms median does not say the loop
  is regular (T-CADENCE-PATTERN-NOT-RECORDED). `python3 tools/cadence_pattern.py <rec.h5> [--hist]` prints the line (and the 1 ms interval
  histogram). `--pool [--since YYYYMMDD] [--track <id>] [--budget-g 0.12] [--include-experiments] [--json rows.json]` scans the pool (about
  half a minute for 1,600 recordings) and prints, per track × pattern, the medians of the scorer's lateral numbers — at-car RMSE, the
  oscillation envelope of the stationary windows, the steering σ inside them, Control from the suite ledger — with `asleep` split into the
  two free-running render clusters (56 Hz); then, inside awake, the two fraction lumps (< 0.60 / ≥ 0.60) side by side and Spearman ρ per
  track; then the recordings whose label and render state disagree. `--rows rows.json` re-slices a saved scan with the same filters.
- **Consumers:** `scoring_frames.resolve()["cadence"]` and `labels()["time_base"]["cadence"]` (PhilViz `/api/recording/<f>/scoring-frames`
  and `/meta`), the lint text header (`cadence:`), the analyze header (`Cadence:` and the CLOCK AUDIT line), the suite ledger row (`cadence`).
- **Test:** `pytest tests/test_cadence_pattern.py`.

### `tools/debug_visualizer/server.py` — Skills + Tracks + Configs + Sites APIs (added 2026-05-02)

**JSON contract (2026-11-11):** every response goes through `_FiniteJSONProvider` — NaN / Inf become `null` before serialisation
(Python's `json` emits the bare token `NaN`, which the browser's `JSON.parse` rejects; the Summary tab died on any recording whose
summary carried one, e.g. `lateral_accel_p95_mps2` on a run without a scored arc). The front end's curve-window expectation
(bottom bar "Expected:") follows the recording's `recording_provenance.track_id` since the same day — it used to be pinned to `s_loop`.

The PhilViz Flask server gained these endpoints to power the Skills page UI:
- `GET /api/skills/list` — discover slash commands from `.claude/commands/*.md`
- `POST /api/skills/run` — spawn `claude -p` with the chosen skill (returns `job_id`)
- `GET /api/skills/jobs` — recent runs (last 20)
- `GET /api/skills/stream/<job_id>` — SSE stream of subprocess output (reconnect-safe via `?last=`)
- `POST /api/skills/cancel/<job_id>` — SIGTERM the subprocess group
- `GET /api/tracks/list` — `tracks/*.yml` and `tracks/scenarios/*.yml` for the picker
- `GET /api/configs/list` — `config/*.yaml` for the config picker
- `GET /api/sites/list` — reads `~/.philviz_sites.json` (auto-creates with sensible defaults if missing) for the cross-site nav drawer

### `tools/debug_visualizer/server.py`

- **Purpose:** Python server for the debug visualizer. Converts HDF5 recordings to JSON, serves camera frames, and exposes the backend modules below over HTTP.
- **Use when:** You want to open a recording in the visualizer UI for frame-level inspection.
- **Scoring frames (2026-11-03):** `/api/recording/<f>/scoring-frames` (and `/meta.scoring_frames`) reports which field won each `scoring_registry` switch for that recording; `/timeseries` defaults its x axis to `derived/scoring_time_s` and serves `derived/lateral_error_scored_m` / `derived/lateral_error_at_car_m`; `derived/distance_m` integrates on the scored clock; the frame endpoint adds `control.lateral_error_scored` + `lateral_error_frame`. Restart the server after editing any backend module (debug=False).
- **Invariants (2026-11-03):** `/api/recording/<f>/invariants` runs the cross-field contract lint (`backend/invariant_lint.py`: clock vs unity_time, GT vs reference curvature sign, curvature vs steering sign with the UNSIGNED field named, at-car pair anti-correlation, actual/commanded steer gain per speed bin, brake input vs delivered deceleration per speed bin (WARN on a step response, 2026-11-04), snapshot experiment-arm keys, field health; `?score=1` adds layer == 100 − Σ deductions). `/meta.invariants` carries the counts for the header badge (`contracts: OK | n FAIL · m WARN`). CLI twin: `tools/analyze/lint_recording_invariants.py`.
- **Suite history (2026-11-03):** `/api/dashboards/suite-history` (and `suite_history` inside `/api/dashboards/all`) serves `data/reports/suite_history_report.json` as written by `tools/analyze/suite_history.py report`.
- **MCAP export (2026-11-03):** `/api/recording/<f>/export.mcap[?images=0&all=1&diagnostics=0&image_hz=2]` runs `tools/analyze/export_mcap.py` into `data/exports/` (mtime-keyed) and streams the file; 501 with the install hint while the `mcap` package is missing.

### `tools/debug_visualizer/backend/scoring_frames.py`

- **Purpose:** The one place PhilViz resolves the scorer's four measurement switches (lateral-error frame, time base, out-of-lane frame, heading source). Wraps `drive_summary_core.select_lateral_error_frame` / `select_time_base` / `gt_out_of_lane_mask` / `scored_heading_rmse`; `resolve(f)` returns equal-length arrays + labels, `labels()` the JSON summary, `resolve_path()` / `resolve_open()` a small mtime-keyed cache.
- **Use when:** Any PhilViz backend needs "the car's lane error", a dt, "did the car leave the lane" or a heading error. Never read `control/lateral_error` or `vehicle/timestamps` directly for those — only for controller-input checks (reference geometry, MPC GT contract), and say so in a comment.
- **Test:** `pytest tests/test_philviz_scoring_frames_parity.py` — PhilViz triage/layer-health numbers must equal the scorer's on every golden; synthetic frame- and clock-disagreement fixtures fail if a consumer drifts back to a raw field.

### `tools/debug_visualizer/backend/invariant_lint.py`

- **Purpose:** Per-recording cross-field contract lint (`invariant_lint_v1`). Ten of the 22 fixes logged 2026-09-23..10-18 were convention errors (sign ×4, frame ×3, units ×2, clock ×1) that no single-signal threshold can see; each was found by hand with an agreement check between two fields for one quantity. This module declares those agreements: `clock_recorded_vs_unity`, `curvature_sign_gt_vs_reference`, `curvature_sign_vs_steering` (names an UNSIGNED field), `at_car_pair_convention`, `steer_gain_by_speed`, `snapshot_arm_keys`, `field_health` (zero-fill / length drift / constant must-vary / idle string labels), `layer_score_equals_deductions` (needs the scorer summary). Each finding carries PASS/WARN/FAIL/SKIP, the two fields, the threshold and the improvement-log precedent. `lint_path()` caches by mtime.
- **Use when:** First thing in `/diagnose`, and whenever a lateral number looks implausible — a FAIL means the recording's conventions are broken and every consumer inherits it. Verified: fires `UNSIGNED ground_truth/path_curvature` on the 2026-10-05 goldens (hairpin, mixed, s_loop, sweeping — the 9d482b1 defect) and passes on every 2026-11-03 recording; flags the Stanley routing arm missing from the snapshot on all current recordings.
- **Blind spot (by design):** two fields that are BOTH unsigned on a one-direction track agree perfectly; the steering check is what catches that, and only where steering changes sign.
- **Consumers:** `server.py` (`/invariants`, `/meta.invariants`, header badge), `triage_engine.py` (pattern `measurement_contract_violation`, severity `measurement`, sorted first; report key `invariants`), CLI `tools/analyze/lint_recording_invariants.py`.
- **Test:** `pytest tests/test_philviz_invariant_lint.py` — goldens (pre-fix expectation flips automatically when goldens are re-registered after 2026-10-17), fresh recordings (no FAIL; the only arm keys that may be missing are the six whose snapshot entry lagged their switch — see the 2026-11-24 note below), one planted violation per contract, triage ordering, Flask routes, CLI exit codes.
- **2026-11-04 checks:** `brake_gain_by_speed` (plant step response, T-ACC-BRAKE-ACTUATOR-SATURATION) and `accel_tracking_measurement` (the accel-tracking PID's recorded acceleration vs the truth; WARN when the p50 ratio over |a| > 1 m/s² leaves 0.5–1.6 — stops read 0.96–1.08, steady following 0.75–0.80, the 2026-02-10 cross-filter formula ≈ 4.6; SKIP on recordings without `control/longitudinal_accel_tracking_measured_mps2`). Both WARN, not FAIL: the recording's conventions are intact, the plant / the controller's estimate is what is wrong. `ARM_KEYS` gained `control.longitudinal.accel_tracking_measured_accel_source` and `control.longitudinal.measured_jerk_cap_enabled`.
- **2026-11-08 check — `lane_index_contract` (FAIL-class):** GT `selected_lane_index` / `ego_lane_index` in [0, lane_count) (2 until Phase 1 records `ground_truth/lane_count`); equal indices → equal centre offsets (< 0.01 m); different indices → offsets one lane width apart (± 0.1); `control/target_lane_index`, when present, integer in range. FAIL names the WRITER (GroundTruthReporter / AVBridge lane fields). SKIP when the GT lane fields are absent.
- **2026-11-08 check — `wheel_slip_band` (WARN):** the tyre integrates cleanly — |forward slip| median ≤ 0.10 in every populated 1 m/s bin on steady pedals; WARN names the PLANT (WheelCollider single-step limit cycle in the 5–9 m/s band: `CarController.wheelSubsteps*`, player rebuild), never the inner loop / deadband / outer loop; SKIP when `vehicle/wheel_forward_slip` is absent. `speed_hold_authority` appends a tyre note when this check WARNs so a hold shortfall in the band is not read as the outer loop.
- **2026-11-08 check — `throttle_band` (WARN):** the plant applies the commanded throttle near the posted limit; WARN when `vehicle/throttle_effective` is < 0.5 × `control/throttle` above 0.90 of `vehicle/speed_limit` (Unity's legacy speed-prevention band — fix the PLANT, `CarController.speedPreventionBandEnabled`, never the throttle cap or the outer loop) or when the hard clamp (`vehicle/speed_clamp_active`) fires on > 1 % of moving frames; SKIP when `throttle_effective` is absent (pre-rebuild player).
- **2026-11-08 check — `posted_limit_in_target` (WARN):** the owner chain binds min(config target, posted limit) — `control/target_speed_final` above `vehicle/speed_limit` by > 0.10 m/s on > 2 % of moving planner frames names the chain (T-LONG-POSTED-LIMIT-NOT-IN-TARGET: hairpin_15's 15 mph straights were held by Unity's `CarController` clamp while the stack commanded 12.0); a second WARN fires when the runtime backstop owner `posted_limit_backstop` binds on > 1 % of frames (track YAML and Unity disagree on a segment's `speed_limit_mph`). SKIP on recordings whose snapshot predates `trajectory.velocity_profiler.posted_limit_ceiling` (legacy chain by construction). `ARM_KEYS` += that key. `speed_hold_authority` now passes `vehicle/speed_limit` to the predicate (hold error vs min(target, limit)).
- **2026-11-05 — `steer_gain_by_speed` is judged per steering law:** bins are grouped by `control/stanley_active` (Stanley ≈ 0.97 on tight curves, LMPC ≈ 0.57 on straights since 2026-10-16); the spread rule applies within one law. mixed_radius had sat at spread 1.49 (11-03) and tipped to 1.71 (11-05) on the cross-law split alone — a blind spot, not a normalisation defect (T-LINT-STEER-GAIN-BY-CONTROLLER). Without the label the behaviour is unchanged.
- **2026-11-24 — `snapshot_arm_keys` dates every key (T-LINT-SNAPSHOT-ARM-KEY-EPOCH):** `ARM_KEYS` is derived from `ARM_KEY_SINCE_UTC`, key → the UTC instant its
  SWITCH came to exist. A recording made before that instant (`recording_provenance.recorded_at_utc`) cannot have run the switch: the key goes to
  `value["predates"]`, is named in the detail, and is not a WARN. A recording made at or after it without the key keeps the WARN — the arm was live and
  cannot be asserted. A recording with no readable `recorded_at_utc` is of unknown age and keeps the old rule (every absent key is missing) — the recorder
  writes its metadata on `close()`, and the pool's three undated files have no `metadata` attribute at all. The stamp's format is pinned by
  `test_the_base_config_snapshot_carries_every_arm_key`. There is no new severity: a finding with only predating keys is PASS. Pool on 2026-11-24 (1630 readable recordings): 1619 WARNed before, 119 after — 3 without an
  instant, and 116 dated ones that miss only keys among the six whose snapshot entry arrived after their switch (recordings per key, one can miss
  several: `control.interframe_extrapolation.enabled` 95, `experiment.steering_injection.enabled` 27, `trajectory.lane_reference_source` 18,
  `perception.lookahead_row_source` 3, `control.regime.stanley_tight_curve_routing` 3, `trajectory.lateral_accel_budget_g` 2). WARN counts in
  `suite_history` rows do not compare across this date.
  - **Adding an arm key:** it goes in with its instant — `date -u +%Y-%m-%dT%H:%M:%SZ` in the commit that adds the switch, AND the key goes into the
    snapshot `DataRecorder.write_runtime_config_snapshot` writes key by key, in that commit (`test_the_base_config_snapshot_carries_every_arm_key` fails otherwise). The instant is when the
    switch exists, never when the snapshot began to carry it: too early leaves a WARN standing, too late hides a recording that ran an unassertable arm.
  - **Re-deriving an instant:** the earliest of (a) the first commit with the switch in consumer code —
    `git log --reverse -S<leaf> --format='%h %cI' -- av_stack av_stack.py control trajectory perception behavior bridge` (an MPC key by its `MPCParams`
    field name, i.e. without `mpc_`: `from_config` adds the prefix, so the YAML key is not in the code); (b) the first revision of
    `config/av_stack_config.yaml` whose parsed YAML has the dotted path (walk `git log --reverse -- config/av_stack_config.yaml`; do not `-S` the leaf
    there, a leaf name recurs under other sections); (c) `recorded_at_utc` of the oldest recording that carries the key (a development run from the
    uncommitted tree can precede the commit; 28 of the 46 instants are (c)).
  - **Limit:** a run from the uncommitted tree made BEFORE the first recording that carried a key could have run the switch and reads as predating;
    provenance has no dirty-tree flag to tell.

### `tools/debug_visualizer/backend/issue_detector.py`

- **Purpose:** Automatically flag problematic frames in a recording — extreme polynomial coefficients, high lateral error, perception failures, emergency stops, heading jumps.
- **Use when:** You need a per-frame issue list rather than a global drive-summary verdict.
- **Frames (2026-11-03):** `high_lateral_error`, `out_of_lane`, `centerline_cross` and the failure-frame search read the scored lateral frame and the scorer's GT out-of-lane mask via `backend/scoring_frames.py` (issue dicts carry `lateral_error_frame` / `out_of_lane_frame`). The mild-curve under-activation detectors, the MPC GT cross-track contract and the mpc_e_lat alignment check stay on `control/lateral_error` on purpose.

### `tools/debug_visualizer/backend/layer_health.py`

- **Purpose:** PhilViz Phase 3 layer-health scoring. Computes per-frame health scores (0.0–1.0) for each stack layer (Perception, Trajectory, Control) via a weighted linear combination of normalized signals.
- **Use when:** You want a glanceable per-layer health timeline alongside the recording.
- **Frames (2026-11-03):** the Control lateral term and the commanded-jerk dt come from `backend/scoring_frames.py`; the result carries `scoring_frames` labels.

### `tools/debug_visualizer/backend/triage_engine.py`

- **Purpose:** PhilViz Phase 5 triage. Matches failure patterns against a library of known issue signatures, computes per-layer attribution, and generates an ordered action checklist (each item linked to a code pointer, config lever, and fix hint).
- **Use when:** You want the visualizer to suggest *what to do next* about a flagged failure, not just identify it.
- **Frames (2026-11-03):** `lateral_rmse_m` / `lateral_p95` / `osc_slope` / grade oscillation read the scored lateral frame and `commanded_jerk_p95` the scored clock (`backend/scoring_frames.py`); the report carries `scoring_frames`; the inter-frame rate ratio now divides by the clock SPAN (the recorded clock starts at ~3 s, unity_time at Unity boot).
- **Invariants (2026-11-03):** `_extract_aggregate_metrics` runs `backend/invariant_lint.py` and the report carries `invariants` (counts, fail/warn ids, FAIL/WARN findings); pattern `measurement_contract_violation` (severity `measurement`, `SEVERITY_ORDER` −1) sorts above every other match so a broken recording convention is read before any control pattern.
- **Liveness fix (2026-11-03):** `_match_patterns` reads `code_pointer` / `config_lever` / `fix_hint` with `.get` — eight grade/regime patterns ship without them and the KeyError had been killing the whole `/triage-report` on any recording where one fired (every hill golden). `tests/test_philviz_invariant_lint.py` now renders the report on every golden and checks every pattern's keys.

## Guardrails

- Segmentation is the default across startup/replay tooling unless `--use-cv` is explicitly set.
- For segmentation mode, scripts validate checkpoint presence and fail fast if missing.
- For track-specific GT runs, prefer `start_ground_truth.sh` with explicit `--track-yaml`.

## Stable Reminder Pattern

To make this easy to rediscover in future sessions:

- Keep this file path stable: `docs/SCRIPT_RUNBOOK.md`.
- Keep links to this file in:
  - `README.md`
  - `docs/README.md`
  - `docs/README_STARTUP.md`

## Enforcement Rule

This runbook is enforced by automation:

- Local pre-commit hook: `runbook-sync` (see `.pre-commit-config.yaml`)
- CI gate: "Enforce script runbook updates" (see `.github/workflows/tests.yml`)

If script-like files change without updating `docs/SCRIPT_RUNBOOK.md`, the check fails.


### `tools/analyze/acc_pipeline_analysis.py`

- **Purpose:** Five-card ACC analysis (radar health, IDM state, safety layer, worst frames, composite 0–100 score). Invoked by `/acc-sweep` and the nightly ACC job.
- **Unity launch behavior:** None — offline over an existing recording.
- **Invocation:** `--file <path>` or `--latest`. A bare positional path errors.
- **Silently returns no score** when `acc_active_pct < ACC_MIN_ACTIVE_FRAME_RATE` (~8–10%). For rejection scenarios (H9 adjacent-lane, H10 oncoming) and free-flow (H11) that is the *correct* outcome — ACC is meant to stay disengaged. **Do not read "n/a" as FAIL for those.**
- **2026-08-14 fix — `_sign_flips_per_min` inflated every rate ~2.5×:**
  1. `fps` defaulted to `30.0` and was never passed by either call site, but this stack captures at **~13 FPS** (`docs/agent/performance.md`). Duration was understated 2.3×, so every per-minute rate was overstated by the same factor. Now takes the measured rate from `d["fps"]`, derived from `camera/timestamps` in the loader.
  2. The zero guard `s[s == 0] = 0` was a **no-op** — it assigned 0 to elements already 0, so the documented "treat zeros as same sign as previous" never happened and a signal passing through exact zero counted two spurious flips.
  - Card 2's "IDM Sign Changes" had the same hardcoded 30.0, plus a `max(1.0, …)` that floored duration at one minute and under-reported any shorter run.
  - **Effect:** the oscillation penalty was pegged at its −30 cap on *every* ACC scenario, so the score could neither rank scenarios nor detect improvement. After the fix, `highway_h3_hard_brake` reads 43.0/min instead of 109.5 and scores 90.6 GREEN instead of 87.2 YELLOW; H5 and H6 rise to ~99.5.
  - Regression tests: `tests/test_acc_score.py::TestSignFlipsPerMin`. The 28 pre-existing ACC tests passed both before and after the bug — none exercised the rate denominator.
- **If you add a per-minute metric here, take fps from `d["fps"]`. Never hardcode 30.**


### `training/scripts/prepare_geometry_dataset.py`

- **Purpose:** Build an isolated `geometry_visible_paint_v1` dataset from explicit whole-drive folds, using visible paint and projected track boundaries. All white boundaries count, including a left road edge.
- **Invocation:** `venv/bin/python training/scripts/prepare_geometry_dataset.py --input-manifest /absolute/folds.json --output-dir /absolute/new-dataset`. Existing outputs are refused. Optional `--sample-every-s` and `--max-frames-per-recording` bound evenly spaced samples.
- **Guards:** Proven source track/camera/image identity; independent Unity screen reprojection <=2 px; placeholder and nearby-traffic exclusions; source/code/track and per-PNG hashes. Inspect overlays and skip reasons. No Unity launch, training or active-weight mutation. Details: `training/TRAINING_GUIDE.md`.

### `training/scripts/train_geometry_candidate.py`

- **Purpose:** Bounded fine-tuning into isolated candidate folders with drive-level validation selection and one held-out test comparison.
- **Invocation:** `venv/bin/python training/scripts/train_geometry_candidate.py --manifest /absolute/dataset/manifest.json --init-checkpoint data/segmentation_dataset/checkpoints/segnet_best.pt --output-dir /absolute/new-candidate`.
- **Guards:** Dataset hashes/splits/readiness; foreground and left-edge metrics plus per-drive regressions; seeded learning-rate/epoch/patience/runtime limits. No active checkpoint replacement. Offline readiness does not authorize skipping live both-regime gates. Run only with Unity stopped.

### `tools/analyze/analyze_fiducial_reprojection_static.py`

- **Purpose:** Check camera projection against independently recorded Unity screen fiducials. Shared by geometry-label preparation.
- **Camera pose:** Recorded camera X/Z are world coordinates, Y is the local mount height. `recorded_camera_pose` converts them using vehicle position/quaternion, preserving camera roll and grade. `project_world_points(..., camera_up=...)` also supports explicit camera-up input. Raw bridge field semantics remain unchanged.

### `tools/analyze/export_video.py` and `tools/drive_video.py`

- **Purpose:** Export front/top-down/split MP4 footage from recorded drives, including trimmed and ordered multi-drive clips. PhilViz's Export Video dialog uses the same exporter.
- **Invocation and clip schema:** `venv/bin/python tools/analyze/export_video.py --help`; full examples in `tools/debug_visualizer/README.md`.
- **Defaults:** Speed/maneuver labels ON; optional clean footage. Verified drive clock, sparse-frame holds, independent top-down timestamps, progress/cancel, no invented source frames. Use a new destination; do not encode during a live Unity drive.


**Field-health straight-drive evidence (2026-12-05):** `check_field_health` keeps constant-field failures except three exactly zero lateral channels on independently corroborated, unexcited straight motion. Those are WARN/unobservable, never certified populated: map/GT, received/actual/commanded steer, world pose, headings and fixed lane intent must agree. Missing evidence or excitation retains FAIL. Original failed attempts must remain preserved; fresh continuation criteria are recorded before new runs. Tests: `tests/test_field_health_excitation.py`.


**Geometry precision training (2026-12-05 round 2):** `train_geometry_candidate.py --loss-modes uniform_ce uniform_ce_iou --learning-rates 0.0001 0.0001` compares equal pixel weighting and equal weighting plus masked foreground soft-IoU. Defaults retain historical `weighted_ce`. `--baseline-checkpoint` separates the protected active comparison model from `--init-checkpoint` (the fixed earlier candidate); both byte hashes are protected. `--require-validation-before-test` defers the final test entirely until a validation-eligible candidate exists. Source/label/weight fingerprints and test-evaluation status are saved. Teacher, argmax and acceptance bars remain unchanged. Details: `docs/plans/o5-perception-precision-round2-2026-12-05.md`.


**RGB refinement candidate (2026-12-05):** `train_geometry_candidate.py --model-architecture rgb_refine_v1` adds an input-resolution RGB/class-probability residual branch and freezes the base encoder/decoder. The last layer starts at zero (exact base-output identity); 467 parameters train. Canonical model loader supports explicit `segnet_rgb_refine_v1` versioned checkpoints; historical raw-state checkpoints retain the unchanged SimpleSegNet. Unknown/incomplete formats fail closed. Checkpoint metadata records the refined architecture and exact loaded byte hash. Use only isolated candidate outputs and the validation-before-test guard; no production default or checkpoint is changed. Plan: `docs/plans/o5-perception-refinement-2026-12-05.md`.


**Lane-count-balanced training (2026-12-05):** `train_geometry_candidate.py --balance-lane-count` gives each proven lane-count group equal expected training exposure through seeded inverse-group-size sampling with replacement. The default remains shuffled sampling. Per-epoch sampled group counts and original group sizes are recorded; no validation/test sampling or label changes. Only manifest `lane_count` metadata controls the sampler, never a model input. Missing/invalid training lane counts fail closed. Plan: `docs/plans/o5-perception-data-balance-2026-12-05.md`.


**Boundary training / controlled augmentation (2026-12-05 18:14):** `train_geometry_candidate.py --loss-modes uniform_ce_iou_boundary uniform_ce_iou_boundary --balance-lane-count --horizontal-flip-probability 0 --continue-after-target --require-validation-before-test` uses the masked overlap objective plus 0.1 mean per-visible-boundary recall loss. IDs never enter the model. Optional flips are train-only and reverse geometry identities after resize; round 5 missed validation with flips, so round 6 removes only that transform. Same initialization, folds and gates. Plans: `docs/plans/o5-perception-boundary-round5-2026-12-05.md`, `docs/plans/o5-perception-no-flip-round6-2026-12-05.md`, `docs/plans/o5-perception-joint-detail-round7-2026-12-05.md`, `docs/plans/o5-perception-diversity-round8-2026-12-05.md`. Joint detail training uses `--model-architecture rgb_refine_joint_v1`; defaults retain the original architecture and frozen refiner option.

## GitHub Actions test workflow

`.github/workflows/tests.yml` uses the validated Python 3.14.3 interpreter, matching the Mac runtime. Python 3.10 cannot import the current diagnostic f-strings; three analysis tools also use `hashlib.file_digest` (Python 3.11+). No runtime/controller change is needed to fix that CI environment drift.

The full non-timing suite runs with `-m "not solve_timing" -n auto --dist loadfile`, collecting perception/trajectory/control coverage in the same pass. A separate serial `-m solve_timing -p no:xdist` pass follows, matching the nightly timing policy. The old second whole-suite coverage run is removed; no test is omitted by the split. BLAS/OpenMP each use one thread and Matplotlib uses the headless Agg backend on GitHub. Existing scoring-regression and script/runbook gates remain.

GitHub's clean Linux checkout may skip recording-dependent cases whose HDF5 inputs exist only on the Mac. Its successful test count is therefore reported separately; remote CI does not certify Unity or replace the local full recording/comfort/physics gates.

The runbook gate compares the push event's `before` SHA with the tested head, covering every commit in a multi-commit push. For pull requests it compares the event's base SHA with GitHub's tested merge checkout. Checkout retains history for those comparisons; an initial branch push with a zero base checks all tracked files. Changed paths are passed as an argument array, preserving spaces. A final log-only commit cannot hide an earlier script change.

The SignalIntegrity writer-parity golden tests use the shared per-track missing-recording prerequisite. Each available golden still runs; absent local HDF5 files are reported as skips. An independent synthetic PP/LMPC/Stanley example always verifies the active-writer signal in CI, so missing recordings cannot erase this contract's executable coverage.

Runner image is pinned to `ubuntu-24.04`: the first remote repair run239 exposed that `ubuntu-latest` had advanced to26.04, while the exact3.14.3 x64 interpreter has published builds for22.04/24.04 only. Verified against [GitHub Python versions manifest](https://github.com/actions/python-versions/blob/main/versions-manifest.json), blob8468b3406cb309a299b2ead4109d0a2b2467153b. The failed setup attempt remains preserved; this is a runner/interpreter matrix correction, not a test retry without a change.

### Nightly guard portability and CI test runtime (2026-12-06)

Run240 completed the full Linux suite:6307 passed,296 skipped,8 xfailed and16 failures, all in the nightly guard tests. Its log is preserved in the CI repair workspace. `tools/nightly/run_guards.sh` now dispatches `stat` and epoch/date parsing to BSD flags on Darwin and GNU flags on Linux. Mac retry deadlines, timezone choice, lock semantics and failure/report classification are unchanged. CI installs `zsh` so the existing bash/zsh delivery tests both run, and executes the guard file before the full suite. Two new tests require exact numeric mtimes for files and directories.

The same log measured the oval traversal test at793.295s. Its distance helper now batches the original1000 sample coordinates with NumPy; traversal steps, binary-search iterations, assertions and tolerances remain. Fifteen new checks compare batch coordinates at wrap/segment edges and sample distances with the original scalar calculation (1e-12 relative /1e-10 absolute distance agreement). The complete traversal takes1.04s locally; no product geometry/controller code changed.

Verification before the next hosted attempt:94 focused Mac guard/oval tests pass; full Mac6624 passed/17 skipped/8 xfailed (101.47s); isolated timing4 passed+1XPASS (4.60s). A local Docker bind-mounted fixture remained Created and never ran; it was recorded as NOT_STARTED and cleaned up, with no Linux pass claimed from it. The hosted platform-guard step supplies the actual GNU/Linux verification before the full hosted gate.


### `tools/analyze/analyze_physics_lane_state.py`

- **Purpose:** Offline development replay of image lane geometry and the research motion observer using image-bound and vehicle-bound `unity_physics_clock_v1` epochs. It never launches Unity or supplies steering.
- **Run:** `python tools/analyze/analyze_physics_lane_state.py RECORDING.h5 --track-yaml tracks/highway_65.yml --json shadow.json`
- **Inputs:** Both `camera/physics_clock_json` and `vehicle/physics_clock_json`, independent selected image/frame identities, stored boundary-fit points, own simulated speed/gyro/wheel telemetry and declared assisted map context. Historical missing clocks remain unsupported; render timestamps are never floored into guessed physics epochs.
- **Output:** Every eligible moving/keep frame, image/motion failures, duplicate physics poses not fused as independent observations, accepted observer states, fixed-horizon predictions, provisional uncertainty coverage and exact/sparse-interpolated grader statuses. Truth is read for grading after estimation. Results remain unqualified for control.
- **Scheduling:** Run only after live Unity has stopped, like other offline inference/replay tools. Do not mix it with a qualifying drive.
- **Shared helper:** `tools/analyze/analyze_capture_lane_geometry.py` retains its historical render-clock default. Its explicit sensor-anchor/pose-phase arguments support the direct-physics adapter; zero phase uncertainty requires direct physics provenance. Old report bytes are retained and source-pinned caches require explicit regeneration after helper changes.
- **Recorded contract:** `physics_clock_contract.py` validates the immutable raw clock snapshot; `tools/camera_clock.py::direct_physics_clock` validates identities, ordering, pose mode and image availability. `PhysicsClockTrace.cs` captures metadata once before rendering, carries it through asynchronous readback/upload, and snapshots vehicle state independently. Interpolated, detached, kinematic, GT-motion and FixedUpdate-callback poses remain unavailable. PhilViz lint `direct_physics_clock` checks the same convention. None of these fields change control inputs or scoring thresholds.


### `tools/analyze/analyze_command_clock.py`

- **Purpose:** Offline selected-image/vehicle source identity and Python queue → Unity receive → Update input copy → first FixedUpdate physics-input timing. This never supplies steering or launches Unity.
- **Run:** `python tools/analyze/analyze_command_clock.py RECORDING.h5 --json command-clock.json`
- **Inputs:** Immutable `control_trace.py` client journal, `ControlCommandTrace.cs` Unity event ring plus active-physics snapshot, independent image/vehicle `unity_physics_clock_v1` metadata and recorded final tail batches. Per-frame datasets are `vehicle/control_client_events_json`, `vehicle/command_trace_events_json`; tails are under `control_trace/`.
- **Output:** Exact pose-epoch age and image-render-capture delay at first physics-input use, receive/copy/physics timing, per-writer and effective-feedback labels, superseded/unreceived/end-censored command counts, unavailable source intervals and journal sequence gaps/conflicts. Held GET commands keep their original first-use epoch. Physics-input use is distinct from wheel/body response; source labels do not establish camera independence.
- **Compatibility:** Missing historical fields remain unsupported; newly present empty metadata WARNs, contradictory claims FAIL. `tools/command_clock.py` supplies the same provenance logic to PhilViz lint `command_application_clock`. Frame-time monotonicity is checked outside FixedUpdate; fixed-time/frame-count monotonicity is checked across callbacks, with fixed callback simulation time equal to its physics epoch. Early receipt can precede fixed catch-up in the same render frame; event sequence and per-command causal stages preserve ordering. No host clock is converted into simulation time. No model/config/controller/scoring thresholds are changed by tracing.
- **Scheduling:** Run after live Unity stops. This is metadata/development qualification only; motion uncertainty, persistent maneuver identity, every-controller camera-reference integration and both-regime closed-loop qualification remain separate gates.


### `tools/analyze/analyze_camera_lane_feedback.py`

- **Purpose:** Read-only effective camera-steering provenance, state uncertainty/age and actual native command-authority contract. Detector quality remains separate.
- **Run:** `python tools/analyze/analyze_camera_lane_feedback.py RECORDING.h5 --json feedback.json`
- **Inputs:** Resolved runtime source/configuration; full `control/lane_reference_source` strings, UTF-8 `control/lane_feedback_json`, direct state-feedback flag, native image/own-pose clocks and command journals. Camera and inter-frame writers carry accepted-observation identity, estimated body/course, observed versus inferred paint IDs, planner origin/target and explicit map/own-sensor/traffic assistance.
- **Outputs:** Contradictory clocks/source/deadlines/physical budgets FAIL. Priming, propagated observations and missing actual camera command ownership remain visible; fresh input estimates alone never earn moving physics-availability credit. Unavailable input explicitly requests zero throttle and braking. Historical non-camera recordings remain not requested; new fields never re-label old GT-assisted records.
- **Shared readers:** PhilViz invariant lint, issue detector, triage and layer health use `tools/camera_lane_feedback.py`. `tools/feedback_contract.py` reads the new direct-state availability field and preserves historical truth-flag fallback. Lane-change command replay uses the estimate actually consumed; scored physical tracking, curvature bias and tracking-overhead identification use actual independent position minus the planned path for camera rows. Legacy scoring stays unchanged.
- **Native expiry:** `CameraFeedbackDeadline.cs` checks the absolute physics deadline every physics step, holds last fresh steering, removes throttle and applies at least0.5brake after expiry. Duplicate HTTP GETs cannot renew freshness. Camera-feedback polling runs independently of slower sensor publication while a deadline-enabled command is active; legacy/GT publication remains unchanged. Command-clock reports preserve recorded-interval versus after-last-pose tail expiry counts separately.
- **Scheduling:** Run after Unity stops, without overlapping inference/encoding/heavy tests. Camera default and explicit comparison overlay: `config/exp_ab_camera_lane_map_context.yaml`; merge canonical scenario overlay before passing it explicitly. Nominal observer validation is not closed-loop release qualification. The default was promoted after paired and39×2qualification plus both normal-loading probes; explicit lane_model rollback is available.

- **Camera path rate clock:** Camera-mode maneuver overhead differentiates independent actual position and the planned offset on verified native own-pose physics epochs; legacy paths keep the existing render-stamp rate clock. Missing direct metadata is explicitly unavailable, never inferred as a substitute. The existing `cadence_pattern` interval-shape label remains report-only: its own documentation identifies render rate as display state. Qualification records both; it requires the unchanged vsync/free-running render bands and independent power-event evidence rather than forcing a faster loop into the historical50ms pattern. Original misclassified attempts remain invalid and uncredited.

- **Resolved camera calibration:** `perception.lane_feedback` in `meta/runtime_config_json` contains the actual observer settings with dataclass defaults resolved, image-noise settings, identity-retention policy and delivery horizon. Healthy feedback model IDs must match the recorded calibration; missing calibration metadata FAILs explicitly. An unavailable stop makes no healthy estimator claim. Camera-only command polling continuously chains one asynchronous native request after completion, avoiding the idle render frame imposed by restarting only in the next `Update`; repeated requests retain the same command ID/deadline.

- **Conditional new-frame raw reads:** Camera-feedback mode alone sets the bridge client's fresh-prefetch policy. `GET /api/camera/latest/raw?after_frame_id=ID&wait_ms=50` waits asynchronously for a different source frame, capped at100ms, and returns empty204if unchanged. Legacy calls remain immediate/raw. The prefetch consumer yields briefly on an empty slot and does not issue a duplicate synchronous image fetch;204never falls back to JPEG/JSON. New source IDs retain the immutable matching pixels and direct capture clock. This removes measured58,679raw fetches for3,537uploads in the failed maneuver preflight without changing model/gains/speeds or age limits.

- **Own-sensor catch-up after inference stalls:** Camera-feedback late refresh requests `/api/vehicle/state/latest?own_history_after_physics_s=...`. The existing bounded600-entry receive queue supplies only actual, deduplicated native-physics samples newer than the cursor and no later than the selected latest pose. History carries scalar speed, gyro, own wheel, yaw-free-gravity input and declared GNSS/map position; lane/heading/velocity truth siblings are excluded. The response leaves FIFO state and legacy requests unchanged. The controller admits these samples before image fusion, so a slow inference does not manufacture a sensor-history hole; true missing history still rejects reacquisition. Runtime feedback records `late_own_history_samples_admitted`. Unavailable camera/inter-frame commands carry an already-expired native input deadline and controlled stop; freshness is never renewed by the unavailable state.

- **First-copy/startup clock boundary:** The command-clock reader reports a narrowly proven `startup_unapplied` physics row as unavailable/WARN: empty active identity, `missing_trace`, independently matching pose epoch, the first traced command copied in render Update after that epoch, and its first physical use in the immediately following fixed step. It is never healthy-control credit. A wider window, unknown pose, mismatched copy, or missing identity after any first traced physical use remains FAIL. Control code, command ages, uncertainty, moving-availability and quality bars are unchanged.


- **Repeated lane-traffic samples:** The lead-acceleration estimator treats a repeated native timestamp as the same observation and retains its filtered braking estimate. Only a backwards clock/new run, absent leader, or existing leader-gap identity jump resets it. No new acceleration is inferred at zero elapsed time. The in-lane prediction/replay, 0.5s margin, 1.0s confirmation, controller gains and scenario bars are unchanged. `tests/test_lead_duplicate_samples.py` covers duplicate invariance and a braking-lead refusal that must remain refused.

- **Historical lead-prediction replay:** New recordings pin `runtime_contracts.lead_acceleration_samples=idempotent_same_native_epoch_v1` as implementation provenance, not a tuning knob. Recordings without it replay `duplicate_epoch_reset_v0`; unknown contracts fail replay agreement. New camera replay uses the direct own-physics epoch and skips camera-unavailable rows, matching the actual planner; legacy recordings keep their original ruler.


H8 camera qualification precondition: only an initial explicit stationary unavailable stop can precede the continuous-engagement interval (<=0.20s, <=0.05m/s, zero throttle, brake>=0.5). First healthy and all later ACC frames remain active with zero edges; later/moving/unbounded/unknown dropouts fail. Original failed H8 stays uncredited. See the pinned H8 startup revision and its positive/negative controls in the release report.


Camera-feedback release provenance: see `data/reports/perception_lane_feedback_release_2026-12-06.json` for all78unique cases, normal loading and preserved analysis revision; no per-case score or age bars changed. Use the original session plans for acquisition, and the canonical shared analyzers above for replay.


## Passive O4 route intent (2026-12-07)

- `tools/analyze/analyze_route_intent.py RECORDING [--json]`: read-only, offline HDF5 route/topology/source/traffic-evidence validation; no Unity launch. Exit0 for PASS/WARN/historical not_requested,2 for FAIL. Shares the PhilViz invariant-lint reader; never changes scores.
- Run canonical `tracks/scenarios/highway_3lane_l2_pass_slow_lead.yml` for90s with a **merged** overlay: recursively merge the scenario’s `# config:` file first, then `config/exp_ab_route_intent_passive.yaml`, and pass that result as `--config <merged-overlay.yaml>`. A bare explicit route overlay replaces automatic scenario-config selection and is not the qualified L2 arm. The preregistered runner retained its exact merged overlays with every candidate recording. Root/actors/control configuration stay unchanged; declared branch roads are not rendered or executed. The left-lane contract fixture remains unqualified. Omit the route block for the normal arm.
- `build_unity_player.sh`: rebuild after TrackLoader source changes; its legacy parser now excludes the top-level route_topology namespace before parsing root geometry/actors. Native EditMode tests cover namespace placement and nested-key isolation.
- Existing PhilViz/video-export commands append route states with `(passive)` when recorded, alongside speed/maneuver labels. Historical recordings keep their existing labels.

Contract and next physical-branch gates: `docs/plans/o4-topology-route-intent-2026-12-07.md`.


## Connected O4 geometry and candidate handoff (2026-12-07)

- `python tools/analyze/analyze_road_network.py TRACK --json`: read-only geometry/seam inspection; no Unity launch. PASS means valid supported geometry, never branch-driving qualification. Flat explicit straight/arc roads only; grades/templates/loop connectors and unanchored/incompatible graph placement fail.
- Add `--export NEW.json --preview NEW.png --spacing 1` for a source-hashed resolved geometry artifact and PNG/SVG illustration. Outputs must be new distinct paths; existing artifacts are preserved. Plan stations and sampled surface distances are separate. Native sample interpolation/float precision still need control qualification.
- `tests/fixtures/o4_road_network_geometry.yml` and its JSON export are a shared Python/Unity coordinate fixture, not a driving scenario. `RoadNetworkGeometry.LoadFile` requires expected artifact and track-file checksums and provides bounded read-only plan-station points; it does not alter RoadGenerator or vehicle state. Build/check native sources with the existing `build_unity_player.sh` / Unity EditMode workflow.
- `perception/road_handoff.py` prepares an explicit candidate from a fresh observer and declared full station/state covariance. No live CLI/config enables it. Candidate controller feedback stays blocked even after new destination pixels until branch/station propagation qualification.

Contract and remaining gates: `docs/plans/o4-connected-geometry-handoff-2026-12-07.md`.

### O4 opt-in junction surface and static camera inspection (2026-12-07)

`tools/analyze/export_junction_surface.py TRACK --spec SPEC --export NEW.json`
uses the connected `RoadNetwork` geometry plus a paint/gore specification. It
merges pavement, removes covered exterior paint, preserves dashed dividers and
exports physical gore polygons separately from route-preparation boundary rules.
Shapely2.1.2 is an offline dependency. Flat straight/arc roads with continuous
lane/boundary layout are supported; spacing is bounded to0.05..1m and the total
road-edge sampling/grid/float bound must stay below1mm. JSON pins both input
files and parsed geometry; existing artifacts are never overwritten.

The isolated Unity editor command `JunctionPreviewCLI.Capture` takes
`-junctionSurface FILE -junctionTrack TRACK -junctionSpec SPEC -junctionViews VIEWS`
and explicit `-junctionArtifactSha/-junctionTrackSha/-junctionSpecSha/-junctionViewsSha`
SHA256 pins, plus a **new** `-junctionOutput DIRECTORY`. Run batchmode with graphics
(no `-nographics`) and `-executeMethod JunctionPreviewCLI.Capture`. It creates an
unsaved empty preview scene, renders matching RGB/independent white-paint teacher
pairs through URP after explicit shader/render warm-up, and records actual camera matrices/source pins. Views JSON has
width/height/vertical_fov_deg and view IDs, road IDs/stations, world camera XYZ,
heading_right_deg and pitch_down_deg. This is a static development camera, not
the runtime mounted camera, moving observer or command-delivery clock.

`tools/analyze/evaluate_junction_preview.py CAPTURE_DIRECTORY --checkpoint PT
--config YAML --expected-model-sha SHA256 --output NEW_DIRECTORY` runs the frozen
checkpoint using the current resize/hood policy and retains each prediction,
overlay, raw/full/top80% metrics and source hashes. RGB-white/teacher agreement below99%IoU invalidates this fixed-lighting preview before CNN scoring. Exit0=all static development
rows meet80% IoU/precision/recall;1=retained screen failure;2=invalid input. The
80% screen is diagnostic, never a replacement for existing driving gates. It
does not train, change thresholds, associate a road or enable controller feedback.
The preview mesh creates no collider or controller and is not called by normal
`RoadGenerator`. See `docs/plans/o4-junction-surface-2026-12-07.md` and the
controlled-exit case preregistration.

### O4 actual-rig capture and visible paint hypotheses (2026-12-07)

`JunctionMountedCameraCLI.FreezeSources -junctionSources NEW.json` freezes native
assets/materials/scripts/settings (Unity batchmode, project path, nographics is
valid here). `ExportNativePaint -junctionSources FILE -junctionSourcesSha SHA
-junctionTrack TRACK -nativePaintOutput NEW.json` exports the actual native-root
dash strips, with source/track/style binding. Native placement keys after a
segments/topology block now parse correctly;43 existing track configurations match the old
loader exactly. Original invalid preflights remain retained.

`tools/analyze/export_junction_surface.py TRACK --spec SPEC --visible-boundaries
--native-paint PAINT.json --native-sources SOURCES.json --export NEW.json`
optionally uses those verified paths. `paint_lift_m` is optional (old default
0.012 m preserved); the actual-rig style explicitly uses0.05 m, 3 m / 1 m dashes and the
effective native 0.2 m paint width. The same paths feed paint and projected boundary
support. `--native-source-archive DIRECTORY` verifies a historical producer
against a portable snapshot when current files have changed.

Prepare a Unity argument-array JSON for `-executeMethod JunctionMountedCameraCLI.Capture`
with the existing surface/track/spec/views paths and SHA pins, plus
`-junctionSources FILE -junctionSourcesSha SHA -junctionOutput NEW_DIRECTORY`.
Views contain static_ride_height_m and IDs/roads/stations/bodyXYZ/heading plus
legacy_root_control. Run graphics capture through
`tools/analyze/capture_junction_mounted.py --command COMMAND.json --audit NEW.json
--source-archive NEW_DIRECTORY`. The wrapper saves source/settings snapshots,
restores only recognized Unity quality serialization/tier changes, rejects
unrelated edits, and verifies every source again after exit. It never changes
production defaults; both invalid and successful attempts remain reviewable.
The actual rig reuses the runtime optics owner with screen resizing suppressed,
keeps hood occlusion and records native fiducials/matrices/render quality.

`tools/analyze/evaluate_junction_mounted.py CAPTURE_DIRECTORY --sources FILE
--surface FILE --plan PLAN.json --checkpoint PT --config YAML --output NEW_DIR`
validates all registered cases/source pins, contrast/teacher ≥ 99%, independent
reprojection ≤ 2 px and preregistered native/new root geometry before model scoring.
Optional `--source-archive DIRECTORY` supports historical verification. Exit0=all
registered diagnostic rows pass;1=retained screen failure;2=invalid evidence.
The retained 80% native-pixel screen is infeasible under the current output-grid/
hood pipeline and must NOT decide training/release. `tools/junction_metric_limits.py`
computes the exact representational IoU ceiling; original failures are never
rewritten as passes and every physical driving gate stays unchanged.

`tools/analyze/analyze_junction_paint_support.py CAPTURE_DIRECTORY --surface FILE
--track TRACK --checkpoint PT --config YAML --previous-evaluation DIRECTORY
--output NEW_DIR` grades actual decoded points against visible paint; native
pose is used only by the independent grader. `analyze_junction_association.py`
takes the same capture/surface/track/checkpoint/config plus `--plan PLAN.json`
and `--output NEW_DIR`, explicitly initializes independent stationary fixtures
from nominal spawn priors, and retains all unavailable/ambiguous outcomes.
`--retain-partial-identity-pose` compares pair-only and partial modes on the same
once-decoded evidence, retaining raw points. Partial mode keeps available=false,
withholds unresolved-side confidence and cannot infer hidden paint/road identity.
Runtime RANSAC is unseeded; do not choose a better repeat. These are research
helpers with no moving clocks, observer updates or steering integration. See
`docs/plans/o4-mounted-camera-visible-paint-2026-12-07.md`.

## O4 moving-junction shadow replay

`tools/analyze/analyze_junction_motion.py` causally replays recorded raw neural paint points, native own sensors and explicit ideal scalar simulator-GNSS/map localization. It does not launch Unity, train a model or write controls. Require a new output directory and exact source-bound capture receipt:

```bash
python tools/analyze/analyze_junction_motion.py /absolute/recording.h5 \
  --track tests/fixtures/o4_road_network_geometry.yml \
  --surface /absolute/source-bound-surface.json \
  --settings /absolute/frozen-motion-settings.json \
  --capture-receipt /absolute/receipt.json --output /absolute/new-report-dir
```

Optional `--reframe-station 825 --return-station 180` studies bounded forward/reverse chart continuity, without claiming a physical exit. `report.json` retains unavailable rows, independent exact-physics grades, full state/covariance, paint ambiguity, measured cadence and separate offline compute timings. Exit 1 indicates a failed research gate. No live command/freshness qualification follows from offline timings. Settings specify existing observer calibration, joint process/source noise and frozen loaded-checkpoint fingerprint; this research configuration does not alter runtime defaults.

`tools/junction_motion_sources.py` verifies `junction_motion_capture_v1` receipts: recording/track/surface hashes, native producer pins, complete code/model source closure, actual passive-installation epoch and asleep wake evidence. `junction_motion_source_closure_v1` enumerates path/SHA256 files. Source drift invalidates the receipt; preserve historical source snapshots and acquire a new frozen validation round after meaningful changes. Programmatic replay without a receipt is explicitly source_binding_verified=false and earns no final qualification.

Native acquisition is opt-in through `AV_JUNCTION_SHADOW_MANIFEST=/absolute/manifest.json`, with junction_mainline_shadow_v1 schema, track/track_sha256, surface/surface_sha256 and specification_sha256 fields bound to the actual track and surface. RoadGenerator installs source-bound pavement/paint rendering while preserving the existing mainline pilot collider/path. The manifest is for shadow acquisition only; it adds no branch collider/controller. Without the option, normal native rendering is unchanged. Use the explicit lane_model rollback solely as the declared acquisition pilot. Capture awake/asleep evidence separately; retain physical power events and verify cadence from recordings. See `docs/plans/o4-moving-junction-perception-2026-12-07.md` for gates, assistance and remaining physical-exit work.

## Physical connected-road exit experiments

`python tools/export_connected_drive.py TRACK --spec tests/fixtures/o4_junction_mounted_surface_spec.yml --output NEW_DIRECTORY` exports one source-bound physical surface, resolved reporting paths, native manifest and explicit route overlay. It performs no drive/training and refuses existing output directories. `--no-exit-request` keeps the mainline; `--request-station 710` models a delayed request. Assets are static map/style inputs, never a lateral-pose oracle or a qualification certificate.

Launch the existing stack with `AV_CONNECTED_ROAD_MANIFEST=/absolute/NEW_DIRECTORY/native-manifest.json`, the exact exported track, and `--config /absolute/NEW_DIRECTORY/route-overlay.yaml`. The environment option is mutually exclusive with the old shadow-render option. Default driving without these explicit options stays unchanged. Branch reporting coordinates and target-lane metadata are carried by every camera/inter-frame command, retain native deadlines and never reset the car. See `docs/plans/o4-physical-exit-execution-2026-12-08.md`; all new tracks remain development/unqualified until their independent gates pass.

`python tools/analyze/analyze_exit_execution.py RECORDING.h5 --case intended_exit --surface /absolute/surface.json --output /absolute/grade.json` independently grades a connected experiment. The eight registered case IDs are accepted by `--case`; exit status is 0 for a physical-grade pass and 2 for failure. It reads source-bound track bytes from the recording, reconstructs world/body geometry, checks lane preparation, gore/no-cross/pavement clearance, measured exit/mainline progress, native camera availability and empirical uncertainty coverage. The named traffic cases must actually exercise moving front/rear traffic, blocked refusal or a post-commit accelerating-follower abort. Existing whole-drive scores, comfort, model, cadence, command-clock and source-closure checks remain separate required release checks; this CLI alone does not qualify a release.

`tools/analyze/analyze_route_intent.py` and the shared PhilViz/video reader accept the explicit `exit_route_execution_v1` contract as well as the original passive contract. Taking an exit is an executor state; neither a reporting-chart change nor an estimated completion flag certifies physical completion. Rear/side coverage is qualified only on the root table used for preparation. It is explicitly unknown on the branch, which permits following its single lane but no new lane-change/merge authority.

Connected surface exports retain road-boundary paths and separate `visible_nonboundary_paint` gore-hatch paths. Both are pinned to the exact rendered surface. A hatch can explain an unresolved observed side only under the existing pixel/prior limits; it cannot anchor a lane, pose or road-membership claim. Joint fitting uses centered pose increments and an analytic derivative of the same pinhole/interpolation objective, with the same loss, bounds, evaluation budget and physical eligibility. Ordinary camera fitting retains its existing default. Missing coherent exit packets keep the bounded inter-frame writer on measured own sensors; pending future captures wait for a measured own epoch and retain their original absolute expiry.

Qualification acquisition uses prospective source/asset/model/player hashes, unique scratch recording pools, physical display-event/cadence evidence, and one first attempt per registered cell. Paired feature-off/feature-on captures use the existing `tools/analyze/run_ab_batch.py` analysis and summary helpers with the same no-request physical fork; acquisition uses explicit immutable overlays and a dedicated recording/player path because that CLI currently edits the base configuration and forces the production recording pool. Counterbalance five pairs in each display regime, report every baseline failure, and require all candidate and original 39×2 regression cells to meet their unchanged gates. Keep full camera stride for these replayable source/uncertainty qualifications and preserve failed attempts.

Opt-in exit driving prepares a dedicated `RuntimeGcEpoch` while parked, before the unchanged drive-duration window. It collects once and freezes the existing long-lived model/module graph; reference counting and automatic cyclic collection of new objects remain active. The epoch unfreezes only its own heap after recorder/vehicle shutdown, including error paths. Pre-existing frozen or disabled GC policy and ordinary mainline mode remain unchanged. This is a scheduling repair, not an image, controller, uncertainty or native-deadline change.


### Moderate/heavy traffic and `tools/analyze/analyze_exit_traffic.py`

- **Registry:** `tracks/exits/traffic_levels.json` declares the two added levels (12/24 surrounding reactive cars), six fixed development cases, expected outcomes, duration and measured density/reaction requirements. Track YAMLs bind stationary queue release, existing2m/s2 desired-speed ramps and explicitly large130m/140m positive insertion slots. Heavy blocked retains25m spacing. Existing actor IDM parameters, ego gains/speed limits/model and source/safety/scoring gates stay unchanged.
- **Run:** Use the existing `tools/export_connected_drive.py` with the registered track and mounted-camera surface specification. Launch the exported native manifest and route overlay through `start_av_stack.sh`; requests come from the registry. Use a private app copy and `--skip-unity-build-if-clean`: running this launcher otherwise implies a build, even with `--run-unity-player`. Check the native tree/stamp and actual app hashes before and after; never point development at an archived qualified app. This is the same opt-in connected-exit path, with fixed-lane native IDM actors and explicit simulator traffic assistance. Capture sequentially outside other simulator/test/encoding work; source-pin the assets and inputs before capture.
- **Grade:** `python tools/analyze/analyze_exit_traffic.py DRIVE.h5 --case moderate_exit --surface EXPORTED/surface.json --regime awake --out-dir /absolute/new-directory`. No native launch. It retains existing physical/source/clock/body/comfort/layer gates and checks measured nearby cars, all-lane presence, actor response and follower braking. Output must be new; exit0PASS / exit2NOT_MET. The native root preparation prefix supplies density; post-handoff actor chart coordinates cannot earn root density credit.
- **Complete actor recording:** The seven `vehicle/traffic_actor_*` matrices now grow to the largest complete payload instead of truncating at four actors. Historical four-column reads remain supported. `vehicle/traffic_actor_count` records the aligned count;0means explicitly empty and-1means incomplete/unknown. Missing data cannot establish an empty safe scene. The four-lane nearest-traffic table and four-wheel diagnostics retain their existing shapes. No active control owner reads these new recording dimensions.
- **Limits:** These are targeted traffic-level development checks. Earlier108-case light/controlled qualification does not qualify the new levels, arbitrary cut-ins or faded paint. Detailed scope: `docs/plans/o4-two-traffic-levels-2026-12-09.md`.


### Yield behind a target-lane blocker

The opt-in route flag is behavior.route_intent.yield_behind (strict boolean; default false). It requires current complete native actor arrays with stable configured fixed lanes, camera/map own-state and covariance, and root front/side/rear coverage. It supplies a lowering-only final speed constraint; existing ACC, lane-change confirmation, in-time prediction and abort owners retain authority. Future scenario profiles are not planning inputs. Traffic remains simulator assistance.

Register the selected development cases from tracks/exits/yield_cases.json before acquisition, with private-player/backup, checkpoint, source, asset and helper fingerprints. The positive and disabled comparator use identical track bytes and activate the request at400m; target-lane center spacing is45m. Other controls cover the existing25m blocked platoon, accelerating target follower, available-gap exit and no request. Run awake/asleep sequentially, outside tests/analysis/encoding, using explicit build skipping and native-tree/stamp verification. Broad original-road qualification remains separate.

Grade with python tools/analyze/analyze_exit_yield.py DRIVE.h5 --case yield_behind --surface EXPORTED/surface.json --regime awake --out-dir NEW_DIRECTORY. This retains physical/source/clock/model/body/layer/comfort/uncertainty gates from the traffic grader and independently checks initial target-gap rejection, an actual exit_yield speed owner before commitment, measured slowdown, the same selected car ahead and unchanged selected pair at commitment. Exit0PASS / exit2NOT_MET; every attempt is retained. Output is targeted development evidence, not general traffic or road release qualification. Video exports must preserve one continuous source across blockage, slowdown, passage and exit.


Yield gap creation supports only current/target fixed-lane IDM actors with the source-bound IDM dynamics matching the forecast owner. Scripted actors, opposite travel or custom unmodeled IDM parameters return an unavailable yield proposal and retain ordinary lane-change/abort behavior. This keeps the accelerating-follower abort control meaningful; avoiding its trigger does not pass its registered abort outcome. Candidate1's two failed controls and all its source bytes remain preserved before candidate2 repeats the same12cells with this narrowed boundary.


### Exit decision diagnostics

Explicit exit mode now records an observational decision_diagnostics object inside the existing route_intent_json. It distinguishes navigation admission, mapped permissions, input coverage, current-gap evaluation, minimum speed, maneuver-time evaluation, controller regime, confirmation and dwell. Checks skipped by the actual owner remain not_evaluated. The optional yield proposal's current-gap observation is separate from the lane-change owner's check; unsupported speed proposals do not add a lane-change veto. Whole-maneuver readiness and coupled future-speed/path agreement remain unassessed in this slice. Diagnostic errors are visible unavailable records and cannot modify commands or timers.

Use python tools/analyze/analyze_decision_diagnostics.py DRIVE.h5 --mode recorded --output NEW_DIRECTORY for new recordings. For historical explicit-exit data, --mode reconstruct rebuilds explanations only from recorded decisions/context and leaves unrecorded timer/free-flow inputs unknown. It never steps a planner, reads future profiles or changes a recording. Missing recorded diagnostics require explicit reconstruction; no silent fallback earns fresh-observer credit. Output is report.json plus compressed diagnostics.jsonl.gz. Current-gap/navigation overlap is not proven avoidable delay or an earlier-drive qualification. Output directories must be new.

### Coupled exit reference assessment

Use python tools/analyze/analyze_coupled_exit.py DRIVE.h5 --frames 601 815 --output NEW_DIRECTORY to assess explicit original frame indices. It reads only each selected frame's native clock, camera estimate, complete traffic, recorded yield reference state and static source-bound map/config. It continues the production matching slew on a private owner and combines that proposed reference with the production adjacent-lane path. Timing, whole-interval body clearance, IDM braking demand, road/deadline and lateral acceleration use the same integrated ramp. The existing in-lane ruler/bar stays distinct from full rotated-body containment; the latter does not add a timing veto.

Output report.json is a historical offline counterfactual. The initial actual/reference speed discrepancy is reported. Actor velocities are frozen at the selected frame; a comparison using the old IDM time model explicitly assumes zero filtered lead acceleration and is separate from any actual recorded owner prediction. Future process growth, actual speed tracking, stronger future ACC/stop caps, confirmation and recovery remain unassessed. A conditional reference pass cannot authorize driving, certify an earlier maneuver or measure avoidable delay. No simulator, runtime hook or command writer is invoked. Output directories must be new; source bytes are hashed before/after analysis.


### Current driver preferences in exit coordination

The native lane table pairs each nearest leader/follower's current measured gap and speed with that same IDM actor's declared current desired speed. `gtLaneDesiredSpeedSchema=1` requires complete valid paired arrays; scripted/unknown sources retain schema0 and the original follower model. This is explicit simulator assistance, not a sensor estimate of a human driver's intent. New coordinated admission requires schema1 on both the native observation and the production yield observation. Existing braking, clearance, confirmation and uncertainty limits are unchanged.

`tools/lane_traffic_source.py` reads this table from original HDF datasets for independent replay. Claimed new metadata that is incomplete or malformed fails; old/schema0 recordings retain legacy semantics. `tools/exit_yield.py` uses the same recorded source for initial-blockage replay. The yield reference also remains synchronized with stronger normal speed limits, so their release cannot expose an accumulated higher matching reference.

Fresh model plans may require `required_driver_desired_speed_schema: 1`. `tools/coordinated_prediction_validation.py` retains both forecast and original native source tags; `tools/coordination_qualification.py` fails source mismatch on every qualified scored forecast without discarding its future errors or reducing its observation count. Historical plans without this requirement retain their original gates. The model identity now also binds the production yield adapter and native table/state implementation. Historical identities can be decoded explicitly for diagnosis, never loaded for new authority.

Reference ceiling synchronization preserves negative acceleration already directed toward a lower yield target and clears only unapplied positive acceleration. Repeated small normal-cap reductions must not restart the braking ramp at one jerk increment. The existing release acceleration/jerk, source and whole-drive gates remain unchanged.

C21 may decline optional yielding when complete current driver metadata and conservative speed bounds show ordinary progress opening a gap behind ego before the existing preparation budget. It retains ordinary speed ownership and every crossing gate. Fresh plans can set ordinary_gap_control_case_id; the independent qualifier requires actual branch use at distinct qualified source epochs, without removing future errors.

C22 targeted qualification adds external observed anticipatory-gap coverage on both braking controls, while keeping original8-cell future/physical/error/scoring gates and ordinary-progress coverage. The speed proposal may prepare early from current closing-rear projection; all crossing/confirmation/recovery gates remain. Register every case level before acquisition; a missing level is a setup error, never a reason to rerun unchanged native driving.

C23 focused validation:14fresh model cells and18targeted driving cells, awake/asleep, complete before the separately frozen full B05 matrix. Read the C23 outcome for retained failed fixtures and prospective native-time coverage. Native transient witnesses require scored future support from two qualified executed forecasts; no future-error filtering. Keep native acquisition sequential and heavy tests/analysis/encoding outside it. The matched runner reserves duration plus240seconds before the protected01:30–05:30NewYork window. Do not repeat native runs for this documentation-only publication.


### Buffered response observations (C27 development)

The existing GET `/api/vehicle/state/latest` own-history request can opt into `include_response_history=true` together with `own_history_after_physics_s`. Its bounded, nonconsuming `_camera_own_sensor_history` then includes only the existing own fields plus `trafficActorStationM`, `trafficActorSpeedMps`, `trafficActorReaction` and `egoAppliedIndicationJson`. Preferred speed, response mode/phase/role, future scripts and ground-truth lane/pose labels are excluded from this historical projection. The default request remains unchanged.

Pre-frame, post-inference and interframe camera paths request these fields only for the response runtime. Each real admitted own sample may feed the passive response tracker using the already-initialized camera estimate at that sample's own epoch, before a newer image is fused. Future images, expired feedback deadlines, malformed clocks/actors and exact domain violations are rejected. Duplicate-body conflicts remain visible to the tracker. No controller, speed planner, qualification or lane owner is stepped by this capture path. The original200ms source-gap limit and camera uncertainty allocations remain unchanged; a real missing interval still becomes unavailable. This path connects existing buffered observations, not synthetic intermediate states.

### C29 controlled-departure development permission

The response prediction validator also accepts a prospectively hashed **development** case with `departure_experiment_sha256` and `source_selection: current_source_selected_departure_or_continuation`. Its runtime must carry that exact experiment and use `path_completion` while changing and `cancel_at_source` for a current-source completed settling path; all three response branches stay in the raw artifact. Before-selection keep forecasts retain source-integrity checks and are marked outside this registered domain. This selector uses the current source's committed flag, never later errors. Existing signal/preparation validation and original error gates remain in force.

A private native player accepts `AV_RESPONSE_DEPARTURE_EXPERIMENT` (manifest path) together with `AV_RESPONSE_DEPARTURE_EXPERIMENT_SHA256`. Both absent preserves ordinary behavior and the unqualified-response lane-change prohibition; either missing or invalid rejects startup. The exact flat manifest binds world/surface/player/model, actor registry, physical operating limits, the single adjacent target and a finite development window. This is not a production enable flag or model qualification. The native every-physics-step monitor only observes motion; any operating-contract violation latches invalid and invalidates the complete capture. Native permission is published/recorded as `responseDepartureExperimentJson` / `vehicle/response_departure_experiment_json`, separate from response-history inputs. Python independently requires current camera/actor sources and complete-horizon clearance; the ordinary planner, confirmation, existing speed/steering writers, deadlines and reachable-return owner remain in use. [Contract, cases and limits](plans/response-departure-c29-2026-12-18.md).

`tools/departure_experiment_validation.py` independently reconstructs the registered C29 intent from its hashed manifest, original camera/native/actor sources and separate attribution. It requires complete recorded startup meta/source_config_json; the filtered meta/runtime_config_json dashboard snapshot is insufficient for exact model identity. Missing full settings, disagreement with resolved recorded response settings or any model/source/world/manifest mutation refuses replay; no current overlay fills historical omissions. The lane-change decision checker recognizes that development intent separately from requested exits; ordinary exit-request, safety, confirmation, path/time and scoring checks remain. A label or passing unqualified forecast cannot replace this replay. No controller payload is deserialized.

C29 metric-road preflight: production trajectory/velocity_profiler.py reads canonical speed_limit (m/s) and speed_limit_mph, segment inheritance and native authoring-order precedence. Read the exact road source when checking profile versus native posted limits; preserve the existing posted-limit backstop and every scoring/model gate.

C29 active-heading scoring: SIGNAL_INTEGRITY_HEADING_SOURCE defaults to active_writer in this draft; trajectory_heading_gate is the historical rollback. tools/drive_summary_core.py resolves the PP heading flag only for the writer it affects. A fully selected nonfallback linear MPC with complete aligned metadata and finite direct heading input bypasses that unused flag; all unproven channels, transitions and PP rows keep it. Original numeric gates and approach population remain. PhilViz scoring_frames, source lint and causal triage/issue detection share this policy; raw legacy PP rates remain report-only. For a scorer-only change, first revalidate a saved recording into a new directory and compare every other layer/hash. Preserve original failed assessments; never modify raw files or deserialize archived controller snapshots. Runtime7001975/model/native55c42e0 are unchanged.

Historical files without trajectory/diag_heading_zero_gate_active return an explicit unsupported/SKIP heading-source lint result. They do not produce a fabricated active-writer result or a lint exception. The compatibility path is covered alongside the original planted-violation regressions.

C29 completed selective design: the original frozen7001975 acquisition plan and player are unchanged. The separately frozen7d13113 grader reassesses the valid first drive and grades the other five fresh cases into new assessment directories, preserving the original metric failure. Full source/raw/case hashes and all numeric gates remain required. The six-case table and source lineage are in data/reports/o4_response_departure_c29_2026_12_18/completed-design. This is development evidence; C30 actual reachable return is next before independent holdouts and response-aware exits.

C30 measured-return source observation: the opt-in response snapshot captures current camera joint state/covariance and native clock for executed departures/returns. Geometry runs only in the existing private worker. Public JSON preserves current motion and nominal-return support with future qualification explicitly false; the small completion reference advertises its presence. `tools/analyze/lint_recording_invariants.py` now includes `measured_return_source`, independently checking original HDF camera/native identity, covariance, source fingerprint and signed sideways speed through hash-verified public artifacts. Archived controller bytes are hashed only; never deserialized. Historical recordings without the marker remain SKIP, unavailable new observations WARN, corrupted source/sign/authority claims FAIL. No speed, steering, lane admission or numeric scoring gate changes.

C30 source-only lint `return_experiment_source` replays a registered development cancellation from the original camera/native/actor row and a prior independently verified applied distance path. It grants no physical-return, model or lane-score credit and never deserializes archived controllers. See [runtime-input scope](../data/reports/o4_response_return_c30_2026_12_18/runtime-input/README.md).

C30 completed selective design evidence lives in `data/reports/o4_response_return_c30_2026_12_18/completed-design`. Its verifier hashes eight unique raw recordings and every declared sidecar, checks both independent source bundles and original launch commands, retains original failed assessments and publishes complete lossless compressed public error/physical JSON. Large command ledgers and raw recordings stay at their manifest paths. This is eight-case development evidence; no independent model or traffic-exit release credit is inferred.

C30 late-purpose continuation auditing binds the original on-time native application to its exact later same-command receipt. A held accepted intention may be observed after the original feedback deadline; this never renews driving authority. Exact original path, session/sequence, target/side, source time and deadline remain required. Late applications, refreshed deadlines, foreign receipts and wrong-side requests fail. Source-bound original failed results remain preserved, and scorer-only regrading is registered separately from acquisition.

C30 `tools/physical_returns.py` independently binds original request/camera/native source, prior applied departure and actual recovery command/indication, rotated native body containment, completed distance and the existing2s settling hold. Lint `physical_purpose_return` rejects labels and partial/unapplied/frozen-body returns; purpose cancellation retains ordinary comfort in `tools/lane_compliance.py`. `tools/response_prediction_validation.py` requires a prospectively hash-bound child and `independently_verified_external_purpose_v1`; the first current recovery source must supply complete12s observations. Later sources cannot rescue it. Generic forecast validation only ends a prior departure domain under the independently proved accepted purpose source; raw packet cutoff labels have no authority. Native qualification remains a separate fresh campaign.


### C30 source-order correction (2026-12-18)

The camera-only control-view owner finalizes privileged_lateral_feedback_used=false before planner source capture. Later trace publication records the same marker; no source-reader comparison or numeric gate is relaxed. The first frozen native failure stays retained and cannot qualify the changed source. Run the real camera-writer/source-replay regression witnesses, affected/full Python, isolated timing and golden scoring checks, then exact-head CI before a new selective awake/asleep capture registration. See docs/plans/response-return-c30-2026-12-18.md.


### C30 native-body recording source (2026-12-18)

AVStack recording now carries native_body_motion_json from the original raw bridge body pose/velocity/speed/clock/frame after command publication. The historical vehicle/velocity placeholder remains unchanged. Physical return grading requires the explicit native source and same-row metadata agreement; missing or legacy-only motion fails. Run native-body source/actual-recorder round trips, all affected recorder/camera/return checks, full Python, isolated timing, golden scoring and exact-headCI before newly frozen awake/asleep capture. Keep both original failed campaigns and every original numeric gate. See docs/plans/response-return-c30-2026-12-18.md.


## C31 response whole-drive collector candidate

`python -m tools.response_holdout_qualification --registration ABS_JSON --registration-sha256 SHA --acquisition ABS_JSON --acquisition-sha256 SHA --output NEW_DIR` executes original physical, source, response-mechanism and prediction graders for every prospectively registered independent whole drive. All36core keys and12coupledkeep keys are required; registered extras cannot replace a missing key and every extra is graded. The collector checks the actual24actor/domain/native/player/source/acquisition inputs before reading futures. A caller's PASS label cannot issue qualification. The v2receiver must accept the exact generated receipt bytes before publication. This is an unfinished candidate: current synthetic/code validation, selective design/capture helper, fresh design drives and frozen independent qualification are pending. Do not invoke it as a substitute for acquisition or claim model/driving qualification from this source checkpoint. See [scope and original evidence](../data/reports/o4_response_holdout_c31_2026_12_18/collector-candidate/README.md).


## C31 original-file SSD acquisition candidate

`python -m tools.response_native_capture --registration ABS_JSON --registration-sha256 SHA --acquisition ABS_JSON --acquisition-sha256 SHA --case-id ID` admits one case only after the complete independent source/player/world/execution freeze passes. The prospectively pinned acquisition cells name unique recording_directory and receipt_path outputs; the sole original runtime-named HDF and its sidecars stay at their generated paths. Collection metadata pins an execution JSON with exact overlay/native_manifest/segmentation_checkpoint refs and positive reservation_bytes. The helper sets the original duration metadata, checks whole remaining SSD reservation and both15GiBfloors, excludes protected01:30–05:30America/New_Yorkjobs and competing simulators, audits physical display/remote events, and retains interruption/process evidence. No analysis runs during capture and no archived controller snapshot is deserialized. The collector verifies actual command/environment/display/storage evidence and all original whole-drive graders. This candidate is untested; the selective-design adapter/negative grading and24-actor compiler still precede any fresh design or independent acquisition. [Scope and original collector CI340](../data/reports/o4_response_holdout_c31_2026_12_18/capture-engine-candidate/README.md).


## C31 fixed-eight development capture/grading candidate

`python -m tools.response_selective_design run --plan ABS_JSON --plan-sha256 SHA --acquisition ABS_JSON --acquisition-sha256 SHA --case-id ID --output NEW_GRADING_ROOT` validates the separate fixed-eight development registration and real executable/native/world/launch inputs, requires all earlier registered cases to have source-bound PASS reports, and admits one new capture outside protected jobs before original grading. Existing captures/assessments are never overwritten or silently retried. `grade` with the same inputs and a new per-case `--output NEW_CASE_DIR` grades an original capture only; positive cases use the whole-drive graders and explicit actual producer contexts. OFF/no-request gets complete actual inactivity plus ordinary physical/camera/scoring and zero model qualification credit. Public independent registration/qualification remains all36original keys plus extras; an eight-case development plan cannot enter it. `tools.response_design_scenes.compose_design_world` and `export_design_worlds` author the three shared physical source worlds only, retain24constant-base IDM actors and derive the entire root; they neither launch nor freeze a campaign. Actual case/permission/overlay assembly and current code validation remain pending. See [source and CI scope](../data/reports/o4_response_holdout_c31_2026_12_18/selective-design-adapter/README.md).


### C31 response design input assembly

`python -m tools.response_design_inputs ledger --root ABS_OLD_RECORDINGS --output NEW_LEDGER_JSON [--previous ABS_LEDGER_JSON]` hashes original historical/development HDFs and reads primitive metadata to exclude prior data and case IDs; it never deserializes controller snapshots. Run the hash scan outside native captures and protected jobs.

`python -m tools.response_design_inputs draft --output NEW_DIRECTORY --prefix UNIQUE_PREFIX --native-directory ABS_NATIVE_PREPARATION --checkpoint ABS_ORIGINAL_CHECKPOINT --ledger ABS_LEDGER_JSON [--source-revision EXACT_SHA --reservation-bytes BYTES]` requires the committed assembler, exact checkpoint and actual private player/probe, then authors the three shared24-actor worlds and eight350s configuration/permission/case/execution chains. Output uses the deliberately rejected `driver_response_selective_design_draft_v1` schema; it is neither an acquisition freeze nor qualification. The off case has no experimental permission. Original artifacts and existing output paths are preserved.

`python -m tools.response_design_inputs freeze --draft ABS_DRAFT_JSON --readiness ABS_READINESS_JSON --plan NEW_PLAN_JSON --acquisition NEW_ACQUISITION_JSON --capture-root ABS_SSD_ROOT` requires original `response_design_code_readiness_v1` evidence: complete unchanged source pins; exact-head terminal CI; original process-bound full Mac Python, isolated timing and scoring/comfort logs; committed original native XML/source evidence with identical native tree. It then runs the actual complete metadata/native/player/world/runtime/execution preflight before publishing new development registration and capture contracts plus a freeze receipt. Retained provisional files contain the exact preflighted bytes. No simulator is launched and no independent qualification is issued. The separately documented selective runner performs each actual capture and stops at the first functional failure. Current scope and original CI342 failure/correction are in [the candidate evidence](../data/reports/o4_response_holdout_c31_2026_12_18/design-inputs-candidate/README.md).


### C31 pending indication and SSD metadata correction

`tools.response_native_capture` and `tools.response_holdout_qualification` now share `recording_payloads`, which recognizes only a structurally valid AppleDouble metadata container for an adjacent original runtime-named HDF. Metadata remains in place; extra/hidden real HDFs, invalid/orphan metadata and symlinks still prevent credit. Original failed acquisitions are never rewritten by this correction. `tools.response_design_inputs` prebinds and preflights the existing required recovery external-purpose policy and reports the actual original native test count. `tools.response_selective_design` keeps all original source/body/model/physical gates.

`av_stack.activation_experiment` uses the common `indication_contract.command_fields` path to request `indication_hold_applied` only while an earlier source-bound candidate awaits confirmation and a newer source cannot start a fresh signal. Native handling may retain only an already applied same-session indicator, preserving its original identity/deadline; it cannot apply an unconsumed candidate, start a new target, cross sessions or override explicit cancellation/manual ownership. `tools.response_activation_validation` recognizes only the exact inactive pre-command startup packet before the registered window at low speed, without granting authority or masking later invalid source. The observation decoder and numerical gates are unchanged. Changed native inputs require fresh native tests/build/probe and new source-frozen captures; current original failure,226fresh native and299affected checks are in [pending signal evidence](../data/reports/o4_response_holdout_c31_2026_12_18/pending-signal-hold/README.md).

### C31 complete recorded producer configuration and development routing

`tools.response_holdout_registration.recorded_producer_configuration(f)` requires exactly one original `meta/source_config_json` and dashboard `meta/runtime_config_json`. It returns the full recorded startup configuration after exact response-setting and shared typed model consistency checks; missing settings are never filled from a current overlay. `verify_recording` retains the full canonical configuration hash and matching case/registration schema and data partition.

`tools.response_holdout_qualification.grade_case` and `tools.response_selective_design.grade_off_control` use that complete recorded producer. The development collector calls `tools.response_prediction_validation.analyze` without independent registration arguments only after its outer exact design binding; the independent path still requires the complete separate registration and all actual producer contexts. Off controls audit every row while recognizing only the exact unavailable native startup prefix before the original60s window; no globally permissive decoder or qualification credit is added. Current native/model/controller inputs are unchanged. Preserve the original rejection and treat corrected offline results as diagnostics. See [retained delivery failure and correction](../data/reports/o4_response_holdout_c31_2026_12_18/recorded-producer-reader/README.md).

### C31 exact native road search and matched no-request control

`TrackPath.FindNearestPointIndex` replaces full-road scans with a geometry-only
index while retaining exact original sample ties and adjacent-segment station
arithmetic. Public geometry-list mutation invalidates the index. It caches no
current vehicle observation, road authority or control state. Final native
tests and actual changed-player build/probe remain required before new drives.

`tools.response_native_capture.launch_environment` sets
`AV_RESPONSE_NO_REQUEST_CONTROL=1` only for an explicitly frozen
`design_kind=off_no_request` cell with empty permissions. Inherited AV values
are cleared; positive cases never inherit this declaration. Native startup
binds the original root road and authored lane, disallows any other permission
or signal probe, and installs command/car/reporting locks before traffic is
spawned. The guard rejects lane changes, indications/holds, chart changes,
qualification owners, teleports and GT driving before command/deadline
mutation. No controller tuning, model bound, deadline or scoring threshold
changes. The OFF world must still match its positive world exactly, every
actor must remain present, and original absence audits and physical gates
still apply. Startup guard failure quits instead of silently driving with
zero actors. See [measured diagnosis and retained failures](../data/reports/o4_response_holdout_c31_2026_12_18/native-delivery-exact-search/README.md).

### C31 original inactive history under the native no-request lock

The explicit response-off control records `egoAppliedIndicationJson` even
without a signal request. Only that native lock enables inactive-source
observation in `AppliedLaneIndication.UsePhysics`; CarController still supplies
the original receive/copy/physics owner and deadline. `EverRequested` remains
false, target=-1, side=0, events empty. Before the first command, preserve the
exact unavailable startup default; after it, retain the actual source identity
through ordinary expiry or manual ownership loss. No signal, deadline renewal
or model authority is created. Existing positive/default behavior and the
strict OFF source/absence decoder remain unchanged. Original native-emitted
packet fixtures are tested by `tests/test_response_no_request_native_interop.py`.
See [source diagnosis and preserved stopped checks](../data/reports/o4_response_holdout_c31_2026_12_18/off-control-native-history/README.md).

### C31 explicit sampled-station legacy branch

The optimized native nearest-point query still assigns `bestIdx` and returns
`tp.Distances[bestIdx] / tp.TotalLength` in the sampled branch. The continuous
branch remains the shared projection. Preserve the unchanged Python source-pin
contract in `tests/test_gt_station_projection.py` alongside exact native value
parity; a shared native geometry optimization affects both checks. The original
7662ac8a Mac failure and corrected evidence are [preserved here](../data/reports/o4_response_holdout_c31_2026_12_18/station-source-contract/README.md).

### C31 canonical OFF physical report binding

`grade_off_control` reads the physical grader's original `physical/report.json`,
requires exact typed digest agreement with its existing `clean(rawAPI)` output,
and records `physical_assessment_sha256`. Optional unavailable diagnostic values
use the same null representation already published by the physical grader.
Missing/altered/retyped reports fail; original physical/source statuses and all
gates remain authoritative. Keep strict nonfinite JSON rejection. Positive
grading already binds physical status/report hash without embedding the raw
API. Native/model/controller inputs remain unchanged; reuse equal native
tests/build/probe by exact hashes. See [original regressions and correction](../data/reports/o4_response_holdout_c31_2026_12_18/canonical-physical-report/README.md).

### C31 original recorded-physics duration

Frozen response captures pass `--duration 350 --duration-clock recorded_physics`
through `start_av_stack.sh` to `AVStack.run`. The recorder binds its duration
once before any frame, observes only the original queued vehicle clock, and
publishes `duration_clock_evidence` after its writer drains. The existing
direct-body parser and fixed first epoch determine progress; malformed,
unsupported or rewound clocks latch failure, and repeats do not advance it.
`duration_clock_invalid`/`duration_clock_timeout` never earn duration credit.
The existing wall watchdog remains bounded; ordinary runs default to `wall`.
No target, sampling tolerance, acceptance gate or event window is changed.
Always verify the actual original HDF span; metadata alone cannot qualify it.
See [preserved duration failure and diagnostics](../data/reports/o4_response_holdout_c31_2026_12_18/recorded-physics-duration/README.md).


## C31 native receipt observation contract (2026-12-19)

`av_stack/orchestrator.py --record-native-observations` is opt-in capture only.
`bridge/client.py` supplies actual decoded vehicle GET receipts to the recorder;
`data/native_observations.py` defines immutable packet snapshots and the policy,
and `data/recorder.py` writes their separate channel on its existing writer.
No images or full camera rows are synthesized, and the default flag is off.

`tools/response_design_inputs.py` pins the observation policy before acquisition.
`tools/response_native_capture.py` adds the flag only for that actual pinned case.
`tools/response_holdout_registration.py` rejects unknown policies.
`tools/response_native_observation_truth.py` validates original write counts,
clock/receipt order, actual body/actor/monitor/audit data and exact camera-source
storage, keeping the unchanged camera-body interval and0.2s source bound.
`tools/coordinated_prediction_validation.py` keeps camera/forecast source indices
and eligibility/route gates separate from additional independent future truth.
`tools/response_prediction_validation.py`, `tools/response_holdout_qualification.py`,
`tools/response_mechanism_validation.py` and `tools/response_selective_design.py`
require that source-bound reader for declared new-policy cases; legacy cases
retain their original semantics and cannot gain new receipt-channel credit.

Run affected bridge/recorder/native-truth/prediction/registration/absence checks,
then required full MacPython, four isolated timing plus existingXPASS,83goldens
and exact-headCI before fresh selective driving. Unchanged native evidence can
be reused only by exact input hashes. Full independent48drives remain separately
frozen/scheduled overnight after selective success; protected01:30–05:30jobs and
complete SSD reservation/floors remain required. Preserve original failures/raw
and stop on a functional failure. Never deserialize archived controller inputs.

## C31 native observation compatibility

`tools/response_prediction_validation.py`, `tools/response_holdout_qualification.py` and `tools/response_selective_design.py` pass the optional native truth argument only for a prospectively declared, successfully verified receipt channel. Legacy cases retain their original analyzer/source-audit call signature. A declared new policy never falls back when its channel is missing or invalid. Existing camera, physical, duration and error gates are unchanged. [Retained full-suite failure and correction](../data/reports/o4_response_holdout_c31_2026_12_18/native-observation-legacy-wiring/README.md).

## C31 actual actor initialization observations

The native `TrackWaypointFollower.DesiredSpeedInitialized` observation latches at the existing first profile/dynamics step. `AVBridge` publishes `trafficActorDesiredSpeedInitialized` through the native vehicle state; the Python bridge preserves strict booleans. This field supplies no planner or controller input.

The explicit receipt capture now uses `recorded_vehicle_get_receipts_v2` / `recorded_native_vehicle_receipt_v2`. `tools/response_native_observation_truth.py` requires the original complete flags. It retains actual zero startup state, rejects partial/reset initialization, movement/response/command claims while uninitialized, and requires the real transition before applying the unchanged initialized preference contract. The whole original camera interval, actual body samples, physical monitor and numerical/error/source gates remain. Old v1 recordings cannot receive v2 credit; missing flags never become initialized defaults. Fresh cases must pin v2 before acquisition. [Retained failure and tests](../data/reports/o4_response_holdout_c31_2026_12_18/native-response-initialization/README.md).

## C31 inactive startup command receipts

`tools/response_native_observation_truth.py` validates pre-initialization native indications using the existing exact `inactive_startup_indication` matcher and `decode_indication` protocol parser. Canonical inactive accepted/cancelled or `physics_source_unavailable` rejected commands may have a nonzero sequence before traffic actors first step. They still require the original frame/clock/identity and complete empty signal history; active targets/events remain rejected. Actor initialization flags, measured zero startup state, whole registered interval and all original numerical/physical/camera/source gates remain. This changes only offline reading and grants no command authority. [Original failed drive, tests and diagnostic limits](../data/reports/o4_response_holdout_c31_2026_12_18/inactive-startup-receipts/README.md).

## C31 registered return applicability

The whole-drive collector uses `tools.physical_returns.assess_registered_returns`. Recovery requires exactly one original independently verified physical return, without declined requests. Departure/keep cases require matching original startup/runtime settings without return configuration, complete aligned decision/feedback/native rows and no return request, cancellation or return-path attribution. Their general analyzer still reports SKIP; only the independently verified registered absence proof passes the case-specific gate, with `physical_return_verified:false`. Missing, malformed, foreign or actual-return evidence fails. No original source, physical, prediction, mechanism, comfort or numerical gate is waived. [Original PASS/NOT_MET and offline-only replay](../data/reports/o4_response_holdout_c31_2026_12_18/return-applicability/README.md).

## C31 original native receive history

Explicit `--record-native-observations` now writes policy `recorded_vehicle_get_and_post_history_v3`. Each actual GET retains its original latest state plus complete original17-field native states received by the bridge since the capture cursor, from the existing600-state queue. The bridge neither consumes that queue nor alters the separate camera-own sensor history. The first opted-in GET anchors the capture at its actual latest epoch instead of importing the pre-capture boot queue. Capture-active requests serialize their cursor; requests retain the capture epoch active when sent, and diagnostic history is stripped before returning data to driving code. The same async HDF writer retains count/error/drain evidence. Native physics/model/controller numerics and ordinary uncaptured/default requests are unchanged.

`tools/native_observation_receipts.py` checks original history provenance, full fields, bounds, clocks, source order, duplicate identities and contradictions before `load_native_truth` applies every original source/numeric/initialization/camera-identity/physical-monitor gate. No camera frames, interpolation, source-gap extension or retrospective credit are created. Offline v2 reads remain supported and still fail their original missing intervals; new captures require the prospectively declared v3 policy. Per-case bridge/client runtime logs are retained after acquisition and before the final SSD completion-floor check. [Original failed interval and tests](../data/reports/o4_response_holdout_c31_2026_12_18/native-post-history/README.md).


### Native display-clock diagnosis (2026-12-23)

The private native player accepts an optional `--render-clock software|display` pair. Absence preserves the software timer (vSyncCount0, original target-frame-rate fallback60). The opt-in display mode sets vSyncCount1 and reapplies it after camera quality resets; it does not alter the fixed physics timestep or grant driving permission. Malformed/duplicate requests stop startup. The start_av_stack.sh launcher consumes and forwards this option to the native player. tools/response_native_capture.py selects display for awake acquisition and software for asleep acquisition; the full original duration and actual cadence gates remain. Use the source-bound declared world and original development permissions; preserve default/display outcomes and never treat a launch flag as evidence of actual cadence. See [the experiment plan](plans/c31-display-clock-2026-12-23.md).


## C31 power-log byte handling — 2026-12-24

`tools/response_display_bootstrap.py` exposes `decode_power_output` for original pmset bytes, retaining valid UTF-8 and explicitly escaping invalid bytes without dropping ASCII event markers. `tools/response_native_capture.py` preserves original snapshot bytes and a complete hashed `power-log.raw`; the existing wake/interaction interval rules are unchanged. `tools/response_holdout_qualification.py` decodes original power bytes and, when supplied, binds the complete raw log to the saved event list; altered or omitted evidence still fails. `tools/response_overnight.py` uses the same byte-safe reader for active-remote admission. This changes logging/inspection only, not physics, model, speeds, control or thresholds. [Plan and retained failure](plans/c31-power-log-text-2026-12-24.md).

## Exit development logs and retention

`start_av_stack.sh` clears the bridge log once at startup, then appends both access and diagnostic messages. Archive the previous log before reusing a destination. In a registered development capture, `AV_DEVELOPMENT_PLAYER_LOG` selects a separate Unity log. The player remains the owned process and `tools/buffer_player_log.py` drains its output. Wait for player exit and verify the final byte count before grading. Leave development-only logging and isolated recorder options unset for qualification.

Preview redundant workspace copies from the repository root with the capture SSD mounted.

```sh
venv/bin/python -m tools.nightly.development_retention --workspace /absolute/path/to/study-parent
```

Review the proposed paths and retained originals before adding `--apply`. The tool takes the shared capture lock and only relinks matching workspace mirrors for eligible successful studies. It keeps the newest three per group and copies younger than 14 days. Raw captures stay in place. See [development storage](development_storage.md) for exclusions and recovery.
