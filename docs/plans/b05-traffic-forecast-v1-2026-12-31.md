# First offline adjacent-traffic forecast

**Decision, December 31, 2026.** Keep the existing mathematical predictor in the driving stack. The learned model improved the probabilities assigned to changes in separation and the five-second speed estimate. It made larger distance errors in repeated braking and gave more false alarms for cars coming from behind. This was an offline synthetic experiment. No runtime configuration, qualification input or driving threshold changed.

## What we compared

The [audited dataset](b05-traffic-training-data-2026-12-31.md) provided 24,576 training windows from 1,536 worlds, 6,144 validation windows from 384 worlds and 6,144 test windows from another 384 worlds. Each world contributes four matched variants at four times. World, behavior family and reaction delay are separated across splits. Variants with identical observations and different futures stay together.

All methods see up to the same two seconds of perfect simulated tracks sampled at 10 Hz through the forecast instant. No future driver action, world identity, private parameters or future ego commands are inputs. This study assumes straight fixed lanes. The gap is longitudinal center separation. A change in vehicle order in adjacent lanes says nothing by itself about collision or permission to merge.

* Constant speed holds both vehicles at their observed speeds.
* The mathematical comparison uses the project's Intelligent Driver Model (IDM), driver responses and actor step at 20 Hz. It estimates effective desired speeds from observed motion and headway, falling back to measured speed when inversion is unreliable. Ego speed and the current indication are held fixed. We report neutral IDM and the median of three driver responses. Their distance errors match on this split. Equal branch votes provide a probability comparison for this study only. The deployed planning logic retains the union of possible responses. This comparison exercises its motion and response laws without running the full planner.
* The learned model fits 64 extremely randomized trees to deviations from constant speed and separation labels. Each tree contributes equal mass to a distribution of joint motion outcomes using its leaf members. The median predicts displacement, speed and signed gap. Applying the sampled gap changes to the present separation gives probabilities of narrowing, steady within 1 m, widening and drawing level or changing order. Crossings are remembered at the three predicted endpoints. A crossing and return between endpoints can be missed. Ground truth and mathematical trajectories use 20 Hz samples.

## Selection and evaluation

All design decisions used training and validation only. A 24-tree pilot had 2.545 m five-second mean absolute displacement error on validation. The 64-tree version had 2.563 m against 2.132 m for the mathematical comparison. For the 64-tree model, projecting motion from the observed gap instead of voting on training labels reduced the validation five-second Brier score from 0.327 to 0.238. Misses fell from 39 to 11 of 58 rear crossings, with 53 false alarms either way. We retained this probability method for the comparison.

We recorded the model, dataset, source and validation hashes and interval adjustments before one final evaluation. Each held-out family has 192 worlds. Mean absolute errors below are in meters of forward travel. The paired differences are learned minus three-response errors. The 95% intervals resample entire worlds within family 2,000 times, preserving the 16 correlated observations in each world.

| Horizon | Constant speed | Neutral IDM | Three responses | Learned | Paired difference and 95% interval |
|---|---:|---:|---:|---:|---:|
| 1 s | 0.156 | 0.046 | 0.046 | 0.054 | +0.008 [0.007, 0.010] |
| 3 s | 1.500 | 1.126 | 1.126 | 1.254 | +0.128 [0.106, 0.151] |
| 5 s | 4.579 | 3.956 | 3.956 | 4.015 | +0.059 [−0.057, 0.182] |

The five-second mean difference is inconclusive. The largest errors tell a clearer story.

| Five-second test measure | Three responses | Learned |
|---|---:|---:|
| Mean error, double braking | 4.681 m | 4.812 m |
| Mean error, delayed rear acceleration | 3.230 m | 3.218 m |
| 95th percentile absolute distance error | 9.80 m | 14.75 m |
| Mean absolute speed error | 1.793 m/s | 1.620 m/s |
| Four-class Brier score, lower is better | 0.532 | 0.430 |
| Adjusted interval coverage, nominal 90% | 80.9% | 83.4% |
| Mean adjusted interval width | 13.45 m | 10.99 m |
| Closing rear car traveled farther than upper bound | 151 / 2,036 | 288 / 2,036 |

For each method and horizon we widened both ends by the nonnegative 90th percentile of validation errors outside the raw interval, flooring the lower limit at zero. The learner's raw 5th–95th percentiles covered 81.7% at five seconds. Neither adjusted interval reached nominal coverage on these new families. The learned upper bound missed more closing cars despite better overall coverage.

Among 4,664 windows that began with the other car behind, we counted a forecast crossing at a probability of at least 50% for diagnostics only. These counts describe overlapping forecast windows. They do not represent independent encounters.

| Horizon | Observed crossings | Misses, math / learned | False alarms, math / learned | Four-class Brier across all windows, math / learned |
|---|---:|---:|---:|---:|
| 1 s | 13 | 0 / 0 | 0 / 0 | 0.029 / 0.027 |
| 3 s | 48 | 9 / 7 | 3 / 2 | 0.328 / 0.299 |
| 5 s | 156 | 66 / 66 | 31 / 42 | 0.532 / 0.430 |

## Failure review and next experiment

All 66 five-second misses for each method occurred during delayed rear acceleration. They shared 63 misses. The fast-rear subset has only 42 windows from five worlds. It cannot establish reliable performance in fast traffic.

The learned model's worst 308 five-second distance errors all overestimated travel at the last observation time in 91 double-braking worlds. In test world 36, row 583, the car traveled 22.75 m. The model predicted 40.16 m and the mathematical estimate was 31.86 m. These are post-evaluation findings. We did not change the model after opening the test split.

For the next study, vary braking onset, release duration, renewed braking and delayed acceleration. Include more independent closing vehicles. Check upper-bound misses alongside aggregate accuracy, and assess crossings between forecast endpoints. Reserve new unseen families and worlds before fitting. A later shadow comparison on independent Unity development tracks should explicitly test noisy and missing observations. Simulation-generated driver frequencies do not establish probabilities for human drivers.

## Reproducibility

The [runbook](../SCRIPT_RUNBOOK.md#offline-traffic-forecast) describes training, verification and inference. The numeric checkpoint, per-example outputs and receipts remain local. The December 31 test split has already been used. Keep its results for reference and reserve fresh data for future model selection and confirmation.

| Artifact | SHA-256 |
|---|---|
| Dataset manifest | `fcd162e5878769df1f9d4f5c722986eedff104711a1d12b35e9e970cc892af90` |
| Numeric forest | `d6e8f4cecc0b354658a432adb2c6a13dee059a2b96b902970f2f085bd5afc312` |
| Frozen comparison | `97b6aefcbca46d1c40de83c0cc0e61ecd70f5ca9a7a10a5653e07eadafffa853` |
| Final metrics | `a4ec8b73d2e141709c326b05f2c54c6db357b443a74b6e2f293b4fbe82084e27` |
