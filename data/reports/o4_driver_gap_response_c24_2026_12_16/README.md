# C24 bounded nearby-driver responses

The opt-in simulator mechanism changes preferred speed smoothly after a visible indication to open, hold or close a gap. Unchanged IDM owns actual following and emergency braking. Lane changes remain disabled in response-enabled scenes until prediction uncertainty and command acceptance/expiry integration are qualified. No new exit authority or default promotion.

Current code checks: 7,904 Python passes (16 skipped,8 expected failures),127 native passes,4 isolated timing passes plus the existing XPASS,66 golden scoring/comfort passes. Separate corrected player and unlaunched backup are byte-verified against216 native/test dependencies. Runtime CI 305 and all eight new world-mechanism drives passed. Minimum camera availability was 99.813919%, with all five empirical three-sigma checks at 100%; prediction/response-aware exit authority remains pending. [Outcome](outcome/README.md).

The first real three-actor off-control drive remains NOT_MET: native camera availability 86.9940%, independent coverage and Speed Compliance fail. The no-response mechanism itself passes. Original images show right-lane fit points on the blinking amber lamp. The all-sided cube emits inward/top faces toward the actual own camera. Six new regressions cover both signal sides and three actual-prefab headings: all luminous triangles must face outside traffic and away from the own camera. Outward wraparound lenses retain positions, dimensions, color, timing and physical footprint. No camera mask, detection filter, model weight, controller, scene, error envelope or grading threshold changes.

All three prior failed attempts and their raw/log/source snapshots remain retained: invalid overlay before recording, zero-actor native startup, and real three-actor camera failure. Seven other arms of each failed experiment remain unrun. All eight fresh off/open/hold/close awake/asleep checks passed with new source and case identities. They establish world-mechanism evidence only.

Next: current-kinematics response prediction with all consistent hypotheses and qualified uncertainty, accepted-command signal integration, then traffic-exit use. B05 follower/preparation/full-release obligations remain pending before B06 on-ramps. C23 targeted exits remain frozen.

[Plan](../../../docs/plans/driver-gap-response-c24-2026-12-16.md) · [Checks](local-checks.json) · [Camera diagnosis](signal-camera-failure-diagnosis.json) · [Source boundary](source-boundary-review.json)
