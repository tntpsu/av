# Simulation training data — proposed track after the B05 baseline

The user proposed a persistent driving world with reactive traffic, pedestrians
and animals, retaining interesting encounters to train a learned driver. This
is a useful direction. The current authorized implementation goal remains B05
coordinated highway exits; B06 on-ramps remains the next driving capability and
B12 higher speed stays separate. This proposal starts no captures, changes no
current qualification input and authorizes no sensor/controller promotion.

## First end goal

Build a reproducible, separate development dataset and train a shadow policy
that predicts traffic or ranks existing checked highway maneuver candidates.
Evaluate on new worlds/seeds/actor styles and complete closed-loop episodes.
Promote only if safety/refusal/uncertainty gates hold while coordination improves
(unnecessary slowdown, delay after a usable gap, exit success and comfort).
Current planning/control remains the baseline and checked execution path.

## What the simulator supplies

Use the existing Unity simulator first. Its reactive IDM/response actors are a
starting point, not a complete model of human road users. Add varied plausible
headways, acceleration, reaction delay, courtesy, route intention, visibility
and lane-choice policies under a separately declared scenario distribution.
Validate those distributions against independent real motion data where
available. Add pedestrians, cyclists, animals and urban topology with their own
later capability contracts; their mere presence does not establish handling.

Record timestamped sensor observations, route intent, ego state/actions, actor
identity/state, model and scenario versions, random seed and outcome. Simulator
truth can create perception labels and future-motion targets; it must not leak
into the deployed model's inputs if the claimed model uses sensors only.

For a driving policy, an episode alone does not establish the right action.
Use validated planner/teacher trajectories, reviewed demonstrations or explicitly
scored action outcomes. Mark failures, interventions and near misses as such;
they are useful negatives and correction opportunities, not automatic positive
imitation targets. A model trained only to copy one teacher inherits its limits.

## Encounter collection and curation

Combine background traffic rollouts with targeted scenario generation. Useful
initial triggers include blocked exit preparation, closing followers, uncertain
gaps, prolonged yielding, rejected/aborted lane changes, missed exits, prediction
error and disagreement between a shadow policy and the baseline. Preserve a
window before and after each trigger plus an ordinary-driving control sample.
Keep replayable state/seed/source information so each encounter can generate
nearby variations in timing, speed, placement and observation quality.

Use bounded storage reservations, rolling buffers, event clips, deduplication and
retention classes instead of retaining every rendered frame indefinitely.
Separate training, development validation and final evaluation by entire drive,
world/seed family and policy variant. Keep **all current independent qualification
recordings out of training and tuning**. Existing separately labeled development
drives may become candidate material after quality and rights/provenance checks.
Do not infer independent samples from many correlated frames of the same drive.

## Staged learning

1. Inventory existing development recordings and labels; define dataset manifests,
   missing channels, exclusions and a fixed evaluation split.
2. Add a bounded event miner and deterministic encounter replay/variation path.
3. Train prediction or candidate-ranking models and run them in shadow mode.
4. Compare frozen models against the same baseline on unseen full episodes;
   include negative/refusal cases and calibrated uncertainty.
5. Grant limited simulator authority with existing safety and execution gates.
   Expand sensing and camera-to-trajectory learning after supported observation
   coverage, latency, data diversity and evaluation justify it.

Simulation success does not establish real-road performance. Appearance,
dynamics, sensing and human-behavior differences require separate evaluation
and independent real data before making that claim.

## Existing examples

- [CARLA traffic simulation](https://carla.readthedocs.io/en/latest/ts_traffic_simulation_overview/)
  provides Traffic Manager, Scenario Runner and probabilistic scenario support.
- [Waymax](https://waymo.com/research/waymax/) supports multi-agent behavioral
  research, logged motion and reactive IDM agents using compact object state.
- [NVIDIA AV simulation](https://developer.nvidia.com/drive/simulation/)
  describes reconstructed/synthetic worlds and closed-loop policy evaluation.

These are references for design choices, not dependencies selected for this
project. The first slice should reuse the current simulator and highway cases.
