# O5 missing road-family training/validation coverage — prospective round 8

Round7 remains NOT READY: validation minimum0.853100, fresh final-test IoU0.859510, left recall0.774907, worst IoU0.794763 / worst left recall0.579523 (mixed_radius). No source regression versus active April. Selected refined weights af72ef077182f5416000348334c147e1dd2ee8d1eea8c27533bae3bb59a67be3. The cohort is consumed; no final-test frames enter training or selection. Prior rounds/misses preserved.

Named data defect, verified from manifest before new collection: training has zero mixed_radius, hairpin_15 or hill_highway samples; validation also has none. Current training includes s_loop/sweeping/highway3lane/I79, so real geometry families used in final evaluation were absent from both learning and selection. Correct that coverage directly. This makes known-family performance the goal; it does not establish unseen-road/scenery generalization.

Collect all eleven whole drives below in scratch storage on the unchanged April checkpoint, awake, camera stride1, explicit start overrides and current default configuration. Labels/names identify collection slots only; metadata track identities must match the original YAML. Preserve first attempts. Every drive must meet the existing collection gates: source/model/config/start proof, awake vsync cadence, >=500 frames, elapsed>=95% requested OR independently verified natural open-road ending >=20s, all scored layers>=95, no collision/e-stop/lint FAIL. Retain all warnings. No tests, training, labeling, replays or encoding during Unity drives. Rebuild first, reuse clean thereafter; nightly window free.

| Slot | Track | Start m | Duration s | Fold |
|---|---|---:|---:|---|
| train_mixed_early | mixed_radius | 20 | 100 | train |
| train_mixed_late | mixed_radius | 950 | 45 | train |
| train_hairpin | hairpin_15 | 60 | 75 | train |
| train_hill | hill_highway | 20 | 90 | train |
| val_mixed | mixed_radius | 1050 | 45 | val |
| val_hairpin | hairpin_15 | 120 | 45 | val |
| val_hill | hill_highway | 450 | 45 | val |
| test_3lane | highway_3lane | 3600 | 75 | test |
| test_mixed | mixed_radius | 1100 | 40 | test |
| test_hairpin | hairpin_15 | 200 | 45 | test |
| test_hill | hill_highway | 600 | 45 | test |

Prepare with unchanged geometry_visible_paint_v1, >=1s/max120 samples per drive, same <=2px/>=3 screen-point calibration gate, inspect overlays and disclose exclusions. Reuse original908 train/182 validation samples byte-for-byte and append only the newly declared train/validation drives. Remove all consumed final-test sources (round1, round2/4, round5/6, round7), retain audit records, use only the four newly declared final drives for test. Hash/pin source/track/code/PNG/parent manifests before training.

No new code/architecture/loss/preprocessing change. Initialize each trial from exact round7 selected refined weights af72..., with both base/detail trainable. Same uniform CE + foreground soft-IoU + boundary soft recall0.1, balanced lane-count sampling, no flips, 512x256 input, argmax, batch6, seed20261205. Two fixed rates0.0001/0.0003, max45 epochs each, patience10, epsilon0.002, total<=20min search, continue after target. Expanded validation now measures these harder families before model selection; original validation bytes and per-source regression checks are retained.

Same acceptance bars, no ruler changes: minimum of four >=0.80 on expanded validation and final test; validation gain >0.002 versus active April; no source overlap/adequately measured left-recall drop >0.01. Test once for final selected validation-eligible candidate, otherwise deferred. Protected active/config bytes, isolated round8 outputs. Implementation already passed36 focused checks, full6490 tests plus isolated timing4pass/1XPASS; no source changes, so repeat tests only if new failures/changes require it. If offline-ready, raw lane geometry diagnostic and original five awake A/B pairs follow. Both regimes/broader candidate coverage before promotion; awake-only constraint and map/GT support remain explicit.
