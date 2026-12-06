# O5 remaining lane-change coverage and video export — 2026-12-05

Preregistered before these fresh runs. This extends the promoted decoder's round-3 evidence; it does not close all of O5.

## Fresh coverage

Run L3, L3b, L3c, L3d, L4, L5 (90 seconds each) and corridor C4 (120 seconds), once in each display regime: 14 first attempts. Use each scenario's declared start and ACC overlay, production defaults `nearest_pair` / `lane_model`, current model weights, no tuning. Save directly to `data/recordings` so the nightly can sample them. Rebuild the player on launches 1, 6 and 12; never displace an existing bridge. No tests, replays or video encodes during a drive. Stop before the 02:00–05:30 nightly window.

Verify settings and cadence from each recording: asleep/free-running or awake-mixed/awake-regular with vsync locked. Reject missing/short recordings and truncated duration (<95% of target). Retain invalid/failed first attempts and their logs; no verdict-driven retries.

Perception coverage requires Perception >=95, every other layer >=95, measured lane accuracy with >=95% coverage, lane-pair delivery >=99%, zero collisions/e-stops and zero lint FAIL. Run the existing lane-change scenario gate unchanged. Its WARN remains WARN, including pre-existing `traffic_actor_reaction` and station-quantisation warnings on reactive followers; those are not silently waived. A new FAIL stops the sequence for diagnosis. Coverage and behavior verdicts are reported separately.

Capture awake L3, L5 and C4 at camera stride 1 for the demonstration; use stride 22 on other cells. Real saved frames only; sparse recordings hold the previous frame. Check that full-rate capture still achieves the requested cadence. No interpolation or claim of a higher source frame rate.

## Model retraining

The active `segnet_best.pt` is the April 4 checkpoint. The latest O5 changes corrected lane decoding, completion and scoring; they did not train a new model. Retraining remains an O5 task if actual segmentation defects persist. Before training, replace the old two-lane paint-colour pseudo-label assumptions with geometry/lane-identity labels for multi-lane roads, inspect labels on curves/grades/traffic, reserve holdouts, train a separate candidate checkpoint and pass offline plus both-regime live gates before promotion. Never overwrite the active checkpoint with the old overnight pipeline.

## Video deliverable

Extend PhilViz's existing Export Video button: whole drives or trimmed clips, ordered clips from multiple drives, front/top-down/split views, MP4 download, progress/cancel and preview. Speed and maneuver labels default ON (user preference); clean footage remains optional. The shared read-only exporter also has a CLI/playlist entry point. Validate source clocks, sparse images, independent top-down capture timing, clip order, labels, cancellation, API bounds/path isolation and a real browser download. After driving, create a labeled montage of actual pass/abort/return maneuvers and verify its frames/duration.

Other ACC/following and broader O5 scenario coverage still remain unless separately demonstrated. O4 exits/on-ramp merges remains after O5; no speed increase is part of this slice.
