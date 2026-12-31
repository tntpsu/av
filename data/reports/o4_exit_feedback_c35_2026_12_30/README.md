# Current-speed traffic exit controls

All 319 Unity EditMode cases passed on native tree `cb66f5a9b56b3b26754ce1f24dede63f77c8eaf2` with no skips. The 213 files under Assets, Packages and ProjectSettings matched before and after testing. The compressed XML contains the original results. The receipt links them to the local Editor log by hash.

Six development drives on `be05c06f` passed at 1280 × 720 with the 200 ms deadline intact. The three follow-up scenarios recorded zero expirations or fallback rows. Active pose age reached nearly 200 ms in all three.

| Scenario | Outcome |
| --- | --- |
| Selective slowing | Full entry 137.88 s after signaling versus 161.46 s in the single matched control. Held the lane to the end. |
| Unexpected braking before commitment | Yield slowdown ended at 146.22 s when the other car slowed to the ego limit. Entry at 195.62 s followed a pass and verified clearance. |
| Fast destination-lane follower | The follower closed at 6.38 m/s. Ego withheld the lane change throughout the drive and deferred selective slowing until after the pass. |

These runs use simulated traffic and lane assistance with shadow prediction. Preserve every development attempt outside independent evaluation. No ramp completion, independent qualification, model promotion or higher-speed credit.
