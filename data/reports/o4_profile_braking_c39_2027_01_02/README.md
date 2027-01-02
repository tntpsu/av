# Braking continuity on a falling speed profile

## Original Unity evidence

C38 at `67ad246b` stopped on January 1 after 18 passes. Drive 19, `open_ahead_keep_coupled`, failed prediction. Five drives were pending. Preserve the original failure and stop record. The recording SHA-256 is `f2f2579ebf16a4d2cc5000542176c68badb4f28a4a718daa00dab783f6f2f71e`.

The registered keep-lane maneuver and source checks passed. Of 63,600 future samples, a single forecast at frame 2143 produced all 34 violations. There were 27 ego station errors and seven ego speed errors. The forecast put the car behind its actual position. The largest station overrun was 1.267 m of error against a 0.840 m bound at 1.85 s. The peak speed error was 1.280 m/s against 1.200 m/s at 1.30 s.

## Why it happened

The car was approaching a posted speed reduction from 12 to 6.5 m/s. The profile owned speed and adaptive cruise control was inactive. The planner at frame 2143 held 10.0582285 m/s and −1.3818150 m/s². The next control interval was 50.0107 ms, while the sampled vehicle pose advanced by just one 20 ms physics tick. Its new profile speed was 9.9903831 m/s. The unconstrained planner step landed about 0.000010 m/s below it.

The old speed clamp treated any such crossing as the end of braking. It set the reference acceleration to zero at frame 2144. The 50 ms forecast advanced farther down the same profile and continued braking until 0.70 s. All five recorded coupled speed reductions showed early resets at different phases. The affected measurement was the car's own braking, independent of which surrounding driver response was predicted.

## Change and limits

The live and private forecast governors now sample speed and tangential acceleration from the same active profile segment. The latter is speed times the change in speed per metre. While tracking a falling profile, the planner can use its slope to avoid requesting excess braking after the peak if the existing hard ceiling permits it. On reaching the target it retains only deceleration supported by both the planner and slope. A level, withdrawn or rising target ends the carry. Other speed owners, the catch-up demand, physical controller limits, traffic rules, grading bounds and qualification gates remain in force.

## Development checks

The code change is `216d0f3f`. Run `venv/bin/python -m pytest tests/test_profile_braking_continuity.py` for the self-contained regressions. They cover the source state on both sides of the clamp, timing phase, profile withdrawal and reversal, competing speed owners, the hard ceiling, unavailable slopes and a private rollout.

The paired offline experiment used all 19 source forecasts per coupled drive whose source time fell between 12 seconds before the first profile reduction and one second after it reached 6.5 m/s. All 95 original forecasts reproduced exactly for ego position, speed, brake, throttle and reference acceleration on the registered response branch. For each version, compare its 50 ms forecast with a separate closed-loop ego simulation seeded from that same source. Use the saved governor, controller and actuator history, the recorded control and physics intervals, 20 ms point-mass integration, and profile lookup offsets of −3, 0 and +3 mm. The offsets span the original source position bound. No later measured vehicle state goes into a forecast. Adaptive cruise was inactive throughout these windows.

| Ego comparison over 12 s | C38 | C39 |
|---|---:|---:|
| Paired windows | 285 | 285 |
| Windows exceeding either bound | 2 | 0 |
| Individual bound violations | 37 | 0 |
| Worst position error as fraction of its bound | 146.1% | 10.9% |
| Worst speed error as fraction of its bound | 106.7% | 21.3% |

Each arm compares 68,400 time points with the original ego bounds of 0.10 + 0.40 × elapsed seconds in metres and 1.20 m/s. The correlated offsets and windows are sensitivity checks. The old simulation produced 30 violations at frame 2143 at −3 mm and seven in close-behind at +3 mm. The original Unity count of 34 is separate. For the other 14 drives, the fully scored keep-lane source nearest 94.24 s matched the original ego outputs exactly in all three response branches.

The prior Unity motion cannot establish how the changed controller drives. Keep these cases as development evidence. Require fresh registered Unity designs including the coupled reduction, followed by fresh independent evidence before qualification. Review settling speed, comfort and braking through the profile change. Do not resume C38 or carry its passes into C39.
