# O5 geometry-label candidate — preregistration 2026-12-05

Before model evaluation or training. This extends the existing O5 plan without changing its live gates. The April checkpoint stays active; candidate outputs and validation recordings remain separate.

## Dataset folds

Keep the pilot's explicit drive folds: late-follower L3b awake (55–85 s) is validation because it motivated this work; C4 awake (55–80 s) and the 12-03 s_loop are training; 12-05 nightly hairpin and 12-02 nightly hill_highway are test. Pilot overlays have been inspected, but no raw-mask metrics have been used to choose these folds; production drive-quality scores are already known.

Add the broader coverage's first valid awake recordings by track, prospectively:

- Train: s_loop, sweeping_highway, L2, C1, i79_nb_km53_climb, both i79_nb_km37_rolling variants. Both rolling variants and C1 share a physical road and stay together in training.
- Validation: highway_65, i79_nb_km3_steep_curve, plus the known L3b diagnostic drive.
- Test: mixed_radius, i79_nb_km180_descent, plus the two pilot test drives. Hairpin, rolling hill and descent geometry thus remain outside this candidate's training fold.

Whole-file SHA256 source identity. Keep the pilot source windows. For other sources use from 5 s to the actual recording end; sample at >=1 s intervals, up to 120 per drive. Preserve every exclusion. Materialize paths/source hashes before preparing or evaluating the dataset. Inspection may reject bad labels; do not move a drive between folds after seeing model performance. If the data fails readiness, report the gap rather than repurpose test sources.

## Bounded search

Canonical SimpleSegNet, active dimensions 512×256, seed 20261205; each candidate starts at the unchanged April checkpoint. Learning rates 0.0001 then 0.0003; at most ten epochs each; batch six; patience three; epsilon 0.002; 30-minute training/validation search budget (excludes data verification, baseline and final held-out evaluation). No augmentation or other knob search in this round.

Selection = minimum of foreground IoU, left outer-edge recall, worst-drive foreground IoU and worst-drive left-edge recall for drives with >=50 labeled left-edge pixels. Validation/test target >=0.80; validation improvement >0.002 over baseline; no per-drive foreground IoU or measured left-edge recall regression >0.01. Select on validation only; evaluate chosen candidate and baseline on test once. Report hood false positives and inspect actual masks. No all-background accuracy shortcut.

A missed offline bar is retained as a missed attempt. Do not retune against the test set. Passing is readiness for live comparison, not promotion. New checkpoint metadata must identify exact loaded bytes. Any alternate-checkpoint live drive uses scratch recording storage, because production pool selection does not yet identify alternate model paths. Both-regime live quality/safety/behavior gates still apply. User currently allows awake tests only, so no promotion can skip pending asleep evidence.
