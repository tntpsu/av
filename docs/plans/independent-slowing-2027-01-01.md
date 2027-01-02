# Independent slowing and lookalike replacements

**P04 · Offline design · January 1, 2027**

The [earlier observer](identity-and-varied-passes-2027-01-01.md) recovered none of 60 hidden followers that slowed on their own. The original fixed-spacing check deliberately rejected gaps that widened by more than one metre. The first experimental check required every individual speed estimate to match through the return. It passed the simple unit example but recovered none of 30 independently slowing cases on the exit-road replay. The radar traces showed noisy lateral speed and delayed camera confirmation.

## Decision rule

Only the offline observer can enable `slowing=True`, with the existing blocker and continuity checks. The fallback considers a single fresh rear fusion after an earlier confirmed follower disappears behind a continuously witnessed blocker. It rejects stale data, other plausible owners, including tentative or expired competitors along the path, and inconsistent motion. Five consecutive pre-loss speed measurements must agree. The returning car needs a pair of joint radar observations within 500 ms, three consecutive measured pairs at confirmation and a distinct current rear box.

Compare the median return speed with the earlier trend and the blocker's measured progress. Require evidence that the gap opened and the follower slowed relative to both. Project the interval to the first measured return using the average of the endpoint speeds. Use the lower speed for the time between that return and visual confirmation. Check the residuals against the 1 m gap, 2 m position and 2 m/s velocity limits. A successful match restores only an analysis label. It supplies no hidden position or planner input.

## Separate challenges

* **Independent braking** uses the same compact, large and sedan combinations. The follower loses 1.65 m/s over 1.5 s starting at 3.3 s. The lead stays on the original path.
* **Replacement** keeps three identical sedans present. The original follower moves into the centre lane behind ego and slows. A trailing sedan overtakes it in the original lane. The observer must keep the two histories distinct. A missed vehicle earns no credit. The synthetic approximation uses local road tangents. Unity places each vehicle on the measured road by station.
* **Fresh camera validation** uses the original frozen RGB detector, experimental wide simulated radar and a separate instance-label pass for scoring. The two maps each have both challenge modes, the unchanged straight pass and the empty-road control. Repeat with both side cameras unavailable for 400 ms and complete sensor loss for two seconds. No pre-loss identity may cross a total outage.

All grading uses anonymous measurements for inference and opens simulator identities only during evaluation. Similar appearance does not establish identity. A physically indistinguishable substitution with no observable competing evidence remains a limitation.

## Synthetic replay results

The final design run repeated six slowing layouts per road on both highways, with five matched radar draws and five additional draws per layout. Four identical-sedan replacement layouts use the same ten draws. These are repeated noisy observations of a small number of road scenes.

| Outcome | Existing observer | Slowing observer |
|---|---:|---:|
| Slowing followers recovered, 1510–1514 | 0/60 | 6/60 |
| Slowing followers recovered, 1610–1614 | 0/60 | 5/60 |
| Verified order changes, both draw ranges | 117/240 | 127/240 |
| Label changes in the slowing layouts | 123 | 112 |
| Replacements observed with distinct histories | 40/40 | 40/40 |

The new observer kept the same per-decision sensor evidence. Both observers emitted 30,468 reports with 1,237 interruptions on the slowing layouts. Neither produced a measured wrong join, unverified report or identity transfer in the challenge. All 40 replacements were already distinguished by the previous observer. These are regression controls. A compact behind a larger car remained particularly hard (2/40 recovered). The exit road accounted for four recoveries, the three-lane road seven.

One development unit case allowed a missed blocker observation after the first return. The revised rule rejects that gap. All 405 targeted checks passed after this correction. The original trial and failed unit log remain separate.

**Fresh RGB validation is pending.** Keep the experimental observer disabled for driving. The next work is to verify the new cases against the actual detector, then examine whether independent images can resolve brief blocker radar interruptions without confusing a replacement.

| Local result inventory SHA-256 | Exit road | Three-lane highway |
|---|---|---|
| 1510–1514 | `f5925015ef84f81dd295d23ac652a530686dafeb31cbc4707b4ced2acd82cedb` | `db4e26359720197ea4c9ae3205ec989701e4c606527610d07f352b37c24f77d7` |
| 1610–1614 | `a0ee15fd24a7103d0186ca5451311204eecb07a2654d76e7c1f08a23cc955135` | `1bb474aee1a346c7617a179ca6fe55e53ce175fe909acc21c1c3014e15c727f6` |

See the [reproduction commands](../SCRIPT_RUNBOOK.md#independent-slowing-and-vehicle-replacement).
