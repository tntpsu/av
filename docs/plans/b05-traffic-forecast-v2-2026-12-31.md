# Second offline traffic prediction study

**Decision, December 31, 2026.** Retain the existing predictor in the driving stack. V2 improved average distance error and detected more rear overtakes in this synthetic comparison. Its upper range still underestimated fast approaching cars more often than either reference, and it lost accuracy in steady traffic. The v2 dataset, models and predictions are offline development artifacts. No simulator capture, driving threshold or qualification input changed.

## What changed

The [first study](b05-traffic-forecast-v1-2026-12-31.md) found large errors on repeated braking and late rear acceleration. This study generated an independent release of 3,680 new worlds with seed `2026123102`. Each family has 160 worlds. Four matched driver variants and four forecast times give 16 correlated examples per world. Every input has two seconds of simulated observations at 10 Hz. There is no camera noise or tracking loss. Driver schedules, absolute positions, seed, family and future commands stay out of predictor inputs.

| New split | Families | Worlds | Paths | Windows |
|---|---:|---:|---:|---:|
| Train | 12 | 1,920 | 7,680 | 30,720 |
| Validation | 5 | 800 | 3,200 | 12,800 |
| Test | 6 | 960 | 3,840 | 15,360 |

Training varies braking intensity, time between pulses, recovery, delayed acceleration and fast approaches. Events change driver speed preferences while the repository's car-following dynamics advance the actors. Validation uses different mechanisms including fading brake pulses, rear restarts and steady drift. The audit matched all 14,720 trajectories against the scalar calculation and independently reconstructed inputs and labels. The three new splits have separate scenario families, delay sets, starting states and histories. No new starting state or history matched those in the previous release.

We combined only the two training splits, giving 55,296 windows from 3,456 worlds. Both new fits use 64 trees, the first study's features, seed and minimum leaf size. We evaluated the frozen v1 weights, unchanged mathematical laws and v2 on identical observations.

* Math uses the original observation-based Intelligent Driver Model (IDM) and three conditional responses. The point estimate is the median. Neutral IDM had the same distance errors here. Equal votes are a diagnostic way to compare probabilities. The live planner keeps the full range of responses.
* V1 predicts deviations from constant velocity. A separate validation control fits that same recipe on the expanded training set.
* V2 learns deviations from neutral IDM. At inference it adds the learned distribution of corrections to the forecast computed from the current history. It projects gap categories at the three endpoints. This can miss a change of order followed by a reversal between endpoints.

On validation the five-second mean absolute distance errors were 3.037 m for v1, 2.954 m with the data change alone, 2.817 m for v2 and 2.778 m for math. The data-only control stayed out of the final comparison. For each method we independently widened intervals on the same validation worlds toward 90% marginal coverage. This scoring adjustment does not affect the point forecasts or driving rules.

## Single frozen comparison

The evaluator locked inputs, weights, methods, validation outputs and interval adjustments before reserving the final run. All six scenario families below were unseen in both training sets. The primary metric is mean absolute error in the other vehicle's forward distance. The last two columns give 95% intervals for the paired error difference in meters, from 2,000 bootstrap draws of entire worlds within families. Negative differences favor v2.

| Horizon | Constant speed | Math | V1 | V2 | V2 minus math | V2 minus v1 |
|---|---:|---:|---:|---:|---:|---:|
| 1 s | 0.180 | 0.050 | 0.062 | 0.044 | [−0.0077, −0.0059] | [−0.0194, −0.0170] |
| 3 s | 1.687 | 0.984 | 1.067 | 0.971 | [−0.0279, +0.0004] | [−0.1118, −0.0800] |
| 5 s | 4.675 | 3.259 | 3.463 | 3.111 | [−0.2028, −0.0937] | [−0.4054, −0.2940] |

The three-second advantage over math is inconclusive. At five seconds v2 reduced mean error by 4.5% against math and 10.2% against v1 under this equal mix of families. Different frequencies of steady driving and unusual maneuvers could change the ranking.

| Five-second distance error by family | Math | V1 | V2 |
|---|---:|---:|---:|
| Stronger second braking | 3.360 m | 4.241 m | 3.349 m |
| Braking after speeding up | 2.854 m | 3.558 m | 3.429 m |
| Rear car accelerates in two stages | 3.839 m | 3.428 m | 2.447 m |
| Fast rear car slows and accelerates again | 4.784 m | 4.720 m | 4.678 m |
| Rear car accelerates late while we slow | 4.061 m | 3.993 m | 3.305 m |
| Steady traffic with small speed changes | 0.655 m | 0.839 m | 1.457 m |

## Uncertainty and overtakes

An overtake here means a car initially behind drew level with or passed ego in an adjacent lane. Labels check every 20 Hz tick. A 50% forecast probability counts as a detection for this diagnostic only. The 3,324 positive five-second windows come from 461 worlds. They are overlapping observations. A positive prediction does not authorize a maneuver.

| Five-second measure | Math | V1 | V2 |
|---|---:|---:|---:|
| 95th percentile absolute distance error | 10.26 m | 10.21 m | 9.18 m |
| Mean absolute speed error | 1.490 m/s | 1.513 m/s | 1.270 m/s |
| Four-class separation Brier score, lower is better | 0.354 | 0.298 | 0.259 |
| Missed overtakes out of 3,324 | 946 | 840 | 654 |
| False alarms out of 7,887 negatives starting behind | 190 | 230 | 248 |
| Adjusted interval coverage | 87.9% | 87.3% | 87.7% |
| Mean adjusted interval width | 15.64 m | 15.19 m | 11.74 m |
| Car exceeded upper bound while closing, out of 7,600 | 780 | 1,105 | 903 |
| Same, closing faster than 3 m/s, out of 2,444 | 215 | 227 | 444 |

The fast-rear subset spans 293 worlds. Of the 444 v2 upper-bound misses in it, 426 came from the fast driver slowing and accelerating again. For example, in world 597 at 3.5 seconds (row 9565), the rear car was 54.92 m behind and closing at 3.57 m/s. It traveled 60.41 m over five seconds. The adjusted upper estimate was 56.76 m for v2, 60.24 m for v1 and 60.80 m for math. This is a post-evaluation diagnosis. No settings were changed in response.

## Next experiment

Use new training draws with varied acceleration after slowing, steady controls and braking after speed increases. Evaluate separate upper-tail calibration for closing vehicles on validation data. Compare miss rates and false alarms at matched coverage and interval width. The December 31 test data is spent. Reserve new worlds and families before the next comparison. Independent development recordings and degraded observation checks still need review before considering shadow use.

The [runbook](../SCRIPT_RUNBOOK.md#offline-traffic-forecast-v2) covers verification, offline inference and generating the interactive comparison from saved predictions. The numeric weights, data and predictions stay outside Git.

| Artifact | SHA-256 |
|---|---|
| New dataset manifest | `713f6ac72f4303623fa532d5e27ff65fb663224d7d99d05a4e02a4a347cec407` |
| Frozen v1 weights | `d6e8f4cecc0b354658a432adb2c6a13dee059a2b96b902970f2f085bd5afc312` |
| V2 weights | `37ad6802049c6a9d237b4b25493a51b37d3080d9302761f35b05930a9766bf1a` |
| Comparison freeze | `612c81d780a9d81936dd73c2db51dba69ac33498dfc490a4f7b5f9a100587008` |
| Final metrics | `70ae2d0f92fe60c82a6fc30b66ab55e1c5c9a4bf73fe14abfea62fa7553476eb` |
