# Predicting adjacent traffic · Synthetic dataset v1

## Scope

Build a first offline forecast of the other vehicle’s movement. The outputs describe motion, not permission to move the ego vehicle. This dataset does not consume recordings from any campaign, start Unity, write to the driving stack or supply qualification evidence. It complements the [development replay examples](b05-event-learning-2026-12-31.md), which remain separate.

A scene includes our prescribed straight-line motion and three cars in the neighboring lane. The middle car is the prediction target. Its leader and follower provide traffic context. The cars use the repository's synchronous IDM car-following code and the target uses its bounded signal-response law. All trajectories run at 20 Hz for 12 seconds. The lane to our left and the lane to our right are equally represented. There are no lateral maneuvers, rendered camera frames, occlusions, tracking errors or real human drivers.

Each world has four variants. First we run without a signal. We then give the same signal to an opening, neutral or closing driver. Only the conditional response changes across the three signaled variants. At signal onset their visible histories are identical. A driver may be constrained by other traffic. Labels come from motion measured after the signal, never from the selected policy name.

## First release

Seed 20261231 generates 192 starting situations per family. The training split includes ordinary parallel travel, fast rear passes, slower leads, braking waves, rear acceleration, ego yielding, queue restarts and cancelled signals. Validation reserves brake and release plus a repeated signal. The final challenge reserves double braking and delayed rear acceleration. The sets have disjoint reaction delays as well as disjoint families. All variants, times and overlapping observations from one world stay together.

| Partition | Worlds | Trajectories | Windows | Distinct inputs | Future observations |
|---|---:|---:|---:|---:|---:|
| Training | 1,536 | 6,144 | 24,576 | 20,684 | 73,728 |
| Validation | 384 | 1,536 | 6,144 | 4,840 | 18,432 |
| Reserved test | 384 | 1,536 | 6,144 | 5,010 | 18,432 |
| Total | 2,304 | 9,216 | 36,864 | 30,534 | 110,592 |

The training set contains 15,171 observations behind ego and 9,405 ahead. In 2,381 samples the other vehicle is behind and closing by more than 3 m/s. This is a sampling description, with no corresponding driving threshold. Ego speeds span 2.50 to 12.00 m/s. Driver response variants are deliberately balanced and do not estimate real behavior frequencies.

At signal onset, five-second outcome categories differed across the three responses in 468 of 1,536 training worlds. In world 345 the other car began 16.18 m behind. After five seconds it was 2.68 m behind, 0.14 m ahead or 2.52 m ahead. These are center positions in different lanes. The examples in the local report emphasize different crossing outcomes for illustration.

## Model interface

See the [runbook](../SCRIPT_RUNBOOK.md#offline-traffic-prediction-data) to generate, verify and read data. The loader returns three aligned arrays and accepts only the training and validation splits. No fitting occurred in this release.

* `history.npy` has shape [N, 21, 9] in float32. Each row covers two seconds through the prediction instant at 10 Hz. Columns in order are ego speed, actor minus ego station, actor speed, leader minus actor station, leader speed, actor minus follower station, follower speed, current signal toward that lane, and signed lane offset. Distances are center-to-center in meters and speeds in m/s. Lane offset is –1 for left and +1 for right. These features assume perfect simulated tracks.
* `outcomes.npz` contains `motion` with shape [N, 3, 3] in float32, ordered at 1, 3 and 5 seconds. For each horizon, values are the actor’s forward displacement, actor speed and signed actor minus ego station. The first two targets support traffic prediction independently of future ego movement. The third also reflects how our car moves.
* `separation` in that file is uint8 [N, 3]. Codes 0, 1 and 2 indicate narrowing, steady or widening center separation. Steady uses a descriptive ±1 m interval. Code 3 supersedes them if the centers draw level or change order at any sampled tick through that horizon. No gap class constitutes a safe merge.
* `paths.npz` contains unrounded paths for audit. `scenes.jsonl` contains the setup, latent driver parameters and world identity. The design and manifest bind the generator, source files, folds and payload hashes. Keep all metadata, file names, row order, driver preferences, absolute stations, unused futures and policy identity out of input features.
* Windows are ordered by world, variant and anchor. The four anchors are 2.0, 3.5, 5.5 and 7.0 seconds. Index an entire world as `row // 16`. Shuffle worlds and account for within-world correlation. Do not randomly repartition rows, count them as independent encounters, or deduplicate identical histories that have different futures.

## Verification and next steps

The audit recomputes every feature and target from the original full-precision paths. It checks actor ordering, acceleration, station integration, neutral-control equality, signal timing, all split boundaries and every file hash. It replays all 9,216 trajectories using the scalar Python actor calculation and compares every saved value against the compiled run. This checks implementation agreement. Both use the same underlying driver assumptions.

A fixed-speed extrapolation of the other car gives training-set mean absolute displacement errors of 0.13, 1.15 and 3.13 m at 1, 3 and 5 seconds. These are descriptive baselines only. No validation or test model metrics have been calculated.

For the first learner, predict a distribution of displacement and speed, then compare calibrated intervals and large closing errors with constant velocity and the existing response model. Report each scenario separately. Assess uncertainty before and after response onset. Before any use outside this synthetic study, review matched Unity development drives, adapt real-time track features, test missing observations and preserve the existing safety checks. A model trained on the simulator can inherit the simulator’s mistakes.
