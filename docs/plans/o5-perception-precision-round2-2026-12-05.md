# O5 precision round 2 — preregistered before training/new test metrics

Continue the user's requested perception improvements. Round 1 remains MISSED. The active April model stays unchanged. User permits awake runs only; no asleep run or promotion may bypass that constraint. No controller/config/speed/decoder changes in this round.

## Named defect and diagnosis

Validation-only round-1 audit: the inverse-sqrt CE weights are background 0.0889/yellow 1.7658/white 1.1453. The three-lane validation model has 94.26% paint recall but 58.98% precision; 83.4% of its false positives are within two input pixels of true paint. Enlarged RGB/label/prediction preview shows an over-wide stripe into asphalt. Camera/RGB resizing does create subpixel uncertainty; do not change labels or scoring to make the candidate pass. Keep geometry_visible_paint_v1 and argmax decoding unchanged.

## Data separation and fresh test collection

Retain the round-1 training (656 frames/9 drives) and validation (182/3 drives). Exclude all four round-1 final-test drives from training, selection and new final-test reporting. Their previous results remain audit-only. Collect four new, full-rate awake recordings, with the April checkpoint, in scratch storage outside the production pool:

- highway_3lane: start_distance 400 m, duration 90 s.
- hairpin_15: start_distance 30 m, duration 45 s.
- hill_highway: start_distance 300 m, duration 75 s.
- mixed_radius: start_distance 120 m, duration 60 s.

Different declared collection start offsets reduce identical-frame reuse. These are fresh drive-level holdouts on known synthetic road families, not evidence of unseen scenery/general real-world generalization. Pin source hashes before training. No candidate inference/metric evaluation on the fresh test until validation chooses a candidate. Preparation/overlays may be inspected for label correctness, never used to choose model settings.

Every collection launch is awake, camera stride 1, start overridden explicitly, scratch recording_dir, unchanged checkpoint/config hashes, bridge must be free. Preserve first attempts. Require recorded source identity/start override, actual loaded-weight hash, real images, >=500 frames, awake vsync cadence and duration >=95% requested or verified natural open-path ending with >=20 s. Record quality/lint and stop on safety/contract FAIL; retain warnings. No tests, labeling, training, replays or encoding while Unity runs. Rebuild on first launch, reuse clean build thereafter; nightly window stays free.

Prepare new test images with the same v1 teacher at >=1 s, <=100 frames per drive. Reuse immutable PNGs and samples for train/val, with their existing hashes; do not remap old test into train/val. New combined manifest pins both parent datasets and all artifact hashes. At least two fresh test drives and 20 test frames remain required; all four intended sources must be accounted for, exclusions disclosed.

## Bounded candidate search

Same canonical SimpleSegNet, 512x256, argmax, no runtime changes. Initialize every precision trial from the fixed round-1 selected checkpoint (SHA256 04962949358f5cbfc36c3e8c6e634a163d29cee3044b677ef209e4201e5b5e77). Compare against BOTH the active April model and round-1 candidate on validation, but final replacement regression bars remain against active April. No change to paint/ignore semantics, foreground scoring or thresholds.

Trials in order, maximum 30 minutes total search: uniform CE; uniform CE + masked foreground soft-IoU loss weight 1.0. Each lr 0.0001, <=30 epochs, batch six, seed 20261205, epsilon 0.002, patience five. Start from identical weights and shuffle seed per trial. Stop early on a validation-eligible candidate. This changes weighting/overlap objective, not architecture. If both stall below target, preserve the miss and diagnose before a new explicitly preregistered search.

Select checkpoint on validation only. The same four metrics must each >=0.80 on validation and fresh test: foreground IoU, left outer-edge recall, worst-drive IoU and worst-drive left-edge recall (>=50 measured pixels). Validation minimum must improve >0.002 over active April; no drive-level IoU/left-edge regression >0.01 versus April. Record precision/recall/hood FP separately. Evaluate fresh test only once for the selected validation-eligible model; a failed validation does NOT consume it. Pin exact tested bytes. Test miss is final for this round; no test-driven retry.

## Functional validation and rollout

If offline-ready, inspect raw masks/nearest-pair lane geometry and conduct five paired awake live cases (April A/candidate B): L2, L3b, C1, hairpin_15, hill_highway, on each scenario's original start/overlay/duration (90/90/120/60/90 s). All recordings scratch-only and exact loaded hashes proved. Every layer >=95, delivery >=99%, measured accuracy coverage >=95%, zero collision/e-stop/lint FAIL; lane-change scenario gates unchanged, every warning retained. No promotion while asleep comparisons remain unavailable. These are lane-perception tests with map/GT-supported control and simulator traffic tables, not sensor-only driving/rear detection.
