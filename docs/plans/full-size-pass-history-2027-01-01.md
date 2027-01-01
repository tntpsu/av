# Keeping a vehicle’s identity through a blocked pass

**January 1, 2027 · Offline design check on the exit road and three-lane highway**

On newly rendered full-size passes with noisy simulated radar, the revised observer kept the same vehicle identity across the rear and side cameras in **106 of 140** trials. The previous observer did so in **89 of 140** on those same inputs. Of the 40 cases with a deliberately obscured follower, the revised observer reconnected 18, up from zero. A vehicle can remain unconfirmed while hidden. The change affects only the history label after independent observations return.

## Why the old observer lost the car

The [corrected vehicle size](surround-recovery-2027-01-01.md) increased the time a lead car could hide a following car. On the original curves the follower could disappear from radar for roughly 2.5 to 4.5 seconds. The short history search stops at two seconds. On the tighter pass, one local rear image track could switch from the blocker to the follower. The first independently supported observation of the follower sometimes came from a side camera.

The [optional observer](../../perception/pass_history.py) keeps the original short search. For longer passes, it checks a bounded sequence of recent observations on the first independent report of a new track.

1. Require two earlier fused rear observations of the follower. During its radar coast, require repeated line-of-sight evidence for a single blocker. Discard evidence on a missing rear view, an incomplete radar rig, ambiguous radar returns or a missed decision.
2. Require a continuously tracked blocker, repeated fused rear observations of it and compatible longitudinal motion. Search for a new radar lifetime for at most five seconds from the last measured follower state. Reject a vehicle already present alongside the follower or a competing return near the expected position.
3. Require two consecutive joint observations within 500 ms of the new track’s birth. Check order, spacing, velocity and displacement in both longitudinal directions. Average the lateral endpoint velocities to allow for the bend. A competing return, reversal or inconsistent spacing vetoes the match.
4. Require a separate fused image of the follower within 1.5 seconds of that match. In the rear view the blocker must still have a current measurement. In a flank view require ordered, separate boxes across frames and a recent projection of the tracked blocker into the leading box. Tiny tentative mask fragments without a projected return can occur around wheels. A confirmed or substantial overlapping detection still vetoes the match.
5. Reconnect only a unique history. Keep the current sensor IDs, timestamps and measurements. Emit no hidden range or invented observations. The 500 ms radar expiry, image clocks, free-space status, planner and driving behavior remain unchanged.

In one new highway example, the follower’s last measured radar state arrived at the 2.89 s decision. At 6.09 s the tracker confirmed a new radar track, 11. The earlier observer labeled the car 06. The revised one associated it with history 04 and reported 04 in the left camera at 7.39 s. The unobserved interval remains a gap.

## Paired results

Each layout set has eight 12-second Unity Edit Mode scenes across two maps, including four curved encounters, two straight passes and two empty-road controls. All traffic cars share the same mesh and paint. The footprint is 4.43 × 1.80 m. Oriented rectangles including ego remained separate at each 10 Hz sample. Front and rear images are 640 × 480 and the revised side images are 480 × 240. The frozen detector and three anonymous emulated radars feed the same observations to both history observers. Simulator IDs and masks are used for grading only.

The original scenes used fresh noise draws 710–719. The new scenes used 810–819 and reversed the passing side. Closing speeds changed to 6.8 and 7.3 m/s, initial spacings to 6.0 and 7.7 m, and the leader’s lateral entry times shifted. The spacings change during each encounter. On the new curves the follower was less than half visible during 20 and 12 rear exposures, with only about 6% and 11% of its unobstructed pixels visible at the worst points.

| Layout and road | Rear-to-side handoffs | Hidden followers reconnected | Label changes |
|---|---:|---:|---:|
| Original exit road | 34 → 47 of 70 | 0 → 13 of 20 | 30 → 17 |
| Original three-lane highway | 36 → 45 of 70 | 0 → 9 of 20 | 30 → 21 |
| New exit road | 44 → 52 of 70 | 0 → 9 of 20 | 30 → 21 |
| New three-lane highway | 45 → 54 of 70 | 0 → 9 of 20 | 30 → 21 |

Each noisy comparison repeats 14 physical passes with ten radar noise patterns. Handoff credit requires one verified history throughout the radar-supported rear and side observations. A correct history link alone does not guarantee the entire handoff. The earlier 75 of 140 figure used a different noise set and camera comparison.

| Condition across both roads | Original layouts | New layouts |
|---|---:|---:|
| Ideal radar, one replay | 8 → 12 of 14 | 10 → 14 of 14 |
| Noisy radar | 70 → 92 of 140 | 89 → 106 of 140 |
| Noisy radar with 400 ms side-camera loss at varying times | 61 → 81 of 140 | 76 → 91 of 140 |
| All cameras and radars unavailable from 3.2 to 5.2 s | 18 → 18 of 140 | 20 → 20 of 140 |

The simultaneous-loss control produced identical counts in both arms. No history crossed the blackout. Credited passes there occurred outside the gap. No wrong-car joins, unverified reports, label reassignments or empty-scene reports were measured across these comparisons. This is limited evidence on scripted layouts.

The new noisy layouts had 21,884 identity reports and 383 interruptions with either observer. Label changes fell from 60 to 42. In the 22 missed follower cases, 12 lacked sufficient blocker evidence, five failed the image separation check, four failed the motion check and one lacked a fresh proposal. The first development attempt missed the tight side-view returns because of small mask fragments. The separate visual check was added before the new renders were evaluated.

## Scope and next checks

The next priority is maintaining trustworthy blocker evidence during intermittent returns. Test three similar vehicles changing order, a hidden car departing its lane, acceleration during occlusion and different body sizes. An indistinguishable replacement following the same path can remain ambiguous. A history label cannot authorize a maneuver or establish that a gap is clear. The [B05 qualification](../agent/capability_dashboard.md) remains separate.

[Reproduction instructions](../SCRIPT_RUNBOOK.md#tracking-full-size-passing-pairs) cover the host guard, review CLI and evidence checks. The following SHA-256 values identify the local result inventories, including source and detector hashes, per-draw packet hashes, geometry, scores and individual history links.

| Review | Exit road | Three-lane highway |
|---|---|---|
| Original layouts | `df4f9e5c74dec591c286191bd85de95cd0029564b585d9b7a06366bb47433afe` | `b7efb65d5c27f9ee5550dadccdc45c1a1526ea56b4436379007ffff8c088dfaf` |
| New layouts | `8844f9fcdd375684f0982edbac8a47236ea43bf17941e7959293f7ec1a5521f4` | `bd595d1758fb5e86aa332c9427106c07669607d0df8a51f9aa3410e479e35178` |
