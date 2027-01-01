# Tracking three similar cars as they change order

**January 1, 2027 · Offline Unity study on the exit road and three-lane highway**

On the earlier full-size passing layouts, the tracker recovered **24 of 40** hidden followers, up from **18**. On new three-car scenes with fresh radar noise, it verified **84 of 140** changes in which car was ahead, up from **83**. All 60 straight-road changes passed. The hardest bend remains unresolved. Nothing from this study controls steering, supplies clearance or changes the frozen B05 candidate.

## Tracking the blocker

A passing car can hide its follower even when the radar sightline misses the blocker’s center by more than half its width. The new observer also checks the corners of the 4.43 × 1.80 m rectangular footprint used in the synthetic radar model. That extra path needs two consecutive measured returns from the same blocker and two fresh rear images with one consistent silhouette containing both projections. Competing blockers veto it.

A second check handles a short interruption in the blocker’s radar returns. The same radar ID must already have returned within the existing 500 ms expiry. The same rear camera track must have remained independently visible throughout, with the same confirmed history on both sides. The follower still needs fresh, separate measurements and consistent motion to regain its old history. The observer supplies no state while a car is hidden.

On the [earlier layouts](full-size-pass-history-2027-01-01.md), 12 of 40 attempts originally failed at the blocker check. Three now fail there. Of the remaining misses, seven fail motion consistency, five lack visual separation and one lacks a fresh proposal. The 40 trials repeat four physical occlusions with ten noise patterns. On the exit road and the three-lane highway separately, recovery rose from 9 to 12 of 20.

## How the comparison works

We rendered four 12-second scenes per road in a private Unity Edit Mode project. Three cars use identical paint and full-size meshes. The fourth scene is an empty road. Oriented vehicle footprints, including our own car, remained disjoint at the sampled 10 Hz poses. The exit road uses 11 m/s and the three-lane highway uses 12 m/s. The bends hide all but about 6% and 11% of the follower at the worst points.

The frozen RGB detector and three simulated radars supply the observations. Simulator identities, instance masks and physical order are available only to the grader. Each pair counts once if its physical longitudinal order changes. Exclude separations under 1 m as ties. For credit, each car needs a distinct, stable history and simultaneous camera and radar observations on two consecutive decisions before and after the change. Any measured wrong order fails the comparison. Missing evidence earns no credit. This is a pairwise measure, so an entire three-car reversal contributes three trials.

During development, draw 1017 on the exit road exposed a merged rear box at 2.79 s. Both observers withheld the ambiguous report from output but had already used it in the visual history. The grader rejected the join in both the noisy and side-loss runs. The new comparisons apply the same merged-box veto before updating either observer. They differ only in blocker evidence. The rerun used identical radar packets and dropped images, verified the join and retained the same report counts. On the earlier five-car clips this earlier veto also suppressed four reports across ten noisy draws. The original comparison mode remains available.

## Results

The final three-car comparison uses draws 1110–1119 after fixing the merged-box issue. Each road has seven physical order changes and eight potential rear-to-side handoffs. Ten radar draws repeat the same camera footage. The totals describe performance on these scripted encounters.

| Noisy comparison | Follower histories | Rear-to-side handoffs | Label changes | Verified changes in order |
|---|---:|---:|---:|---:|
| Earlier layouts, both roads, draws 810–819 | 18 → 24 of 40 | 106 → 112 of 140 | 42 → 36 | — |
| Three cars, exit road | 9 → 10 of 20 | 61 → 62 of 80 | 11 → 10 | 40 → 41 of 70 |
| Three cars, three-lane highway | 9 → 10 of 20 | 66 → 67 of 80 | 21 → 20 | 43 → 43 of 70 |
| Three cars, both roads | 18 → 20 of 40 | 127 → 129 of 160 | 32 → 30 | 83 → 84 of 140 |

| Maneuver | Verified with revised tracker | Why changes were missed |
|---|---:|---|
| Two outside cars reverse the order of all three cars on a straight | 60 of 60 | All three retained distinct labels. |
| Blocker and follower overtake a third car on a bend | 24 of 40 | Ten changes lacked joint observations. Six more lost identity continuity. |
| Third car pulls out and overtakes both on the other bend | 0 of 40 | Neither pair had enough joint observations on both sides of the change. |

The last bend also missed all four changes across the two roads with ideal radar. The follower disappeared from confirmed camera and radar reports before the third car first gained joint support. Later, the third car and the blocker lost simultaneous radar support before their order reversed. Review camera separation and radar coverage alongside the vehicle next. Preserve the requirement for measured position when judging order.

There were no wrong orders in 4,669 comparable noisy decisions, no wrong or unknown joins and no identities reassigned to another car. Every accepted blocker was independently verified. Both observers issued 10,563 reports with 312 interruptions. Restoring a label did not fill a gap.

With both flank cameras withheld for 400 ms at varying times, verified changes rose from 82 to 83 of 140 and handoffs from 116 to 117 of 160. With every camera and radar absent from 3.2 to 5.2 s, neither observer retained any of the 160 three-car handoffs or credited a change across the outage. No pre-outage identity returned. The empty controls remained silent.

## Reproduction

Follow the [runbook](../SCRIPT_RUNBOOK.md#tracking-three-similar-cars). Retain source, renderer, detector and per-draw input hashes. The example video shows a successful straight-road reversal on the three-lane highway from the diagnostic rerun, draw 1010. The held-out results above use a separate noise set.

| Local result inventory SHA-256 | Exit road | Three-lane highway |
|---|---|---|
| Five-car comparison 810–819 | `8cfb3c0164f7f374537ecd4695b25a9f1509715337677788bdb722763d1528aa` | `a8be353715f5e07d82c955a61de88b8eb4863bd0c0f0aad753a3a638dba4e88f` |
| Three-car diagnostic rerun 1010–1019 | `c1e6e5b762e9e61756ea3256793223e48b1106e72043ecc924e7f4b7e7ad5bb5` | `39bd460aa1a9df41b56be3312f031c850aa0d6478711d40a4653880951e896b7` |
| Three-car final 1110–1119 | `2ad0b9ad303160000f1af53024f3e48018b1ec759633ee9cf0ef5cb77b5436d8` | `b5225a759effb204cc4ecb96e53a3a2a19be310bd359de432e351abd63ec4817` |
