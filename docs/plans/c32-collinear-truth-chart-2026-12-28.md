# C32 straight body-truth chart correction — 2026-12-28

The overnight C32 candidate passed all four awake design drives, then stopped
on the third of 24 independent cases. Two cases passed; the third was NOT_MET;
21 cases were never captured. No independent qualification receipt exists.

## Problem and correction

`awake_close_ahead_keep_coupled` scored phases 1–3 but excluded required phase 4.
Its root road has two geometrically continuous straight segments: 2100m at
12m/s and 5900m at 6.5m/s. The prediction grader clipped body truth to segment 0,
so valid later native observations on the same straight road became NaN. The
source, acquisition, physical, operating-support and return checks passed.

The grader now projects onto the initial contiguous collinear flat straight
prefix, stopping at the first curvature or position/heading/station
discontinuity. It never resumes after a curve or changes road identity. The
same chart bounds apply to camera-aligned and independently retained native
body truth. RoadCurve continues to reject nonzero grades. Geometry comparisons
use its existing numerical identity tolerance; prediction limits are unchanged.
The report records the chart extent and number of straight segments.

For offline diagnosis, the response reader can explicitly check an intact
original registration source root. Every original source hash and production
model identity remains verified; no pins are rewritten. The result marks the
offline use and cannot issue qualification. The whole-campaign collector still
requires its own complete frozen executable/grader closure and unique coverage.

## Evidence and next gate

The original producer remains frozen at
`94e958968414dba028bc456ed6ba563132cc0f8f`; no controller, perception, native,
model, map, speed, threshold, duration, case or acquisition contract changed.
All 66 model-source files and all 212 native preparation inputs match exactly.
Original recordings, STOP, manifests, receipts and reports remain unchanged.

The corrected offline grade of the failed recording scores 62,880 future
points with zero original-envelope violations. Prediction and mechanism pass,
including all four required phases. Both earlier passing control recordings
also pass; their original future-error files are compared byte for byte.
These are saved-recording revalidations, not new drives or qualification.

Local validation includes chart boundaries, both future-truth channels, road
eligibility, unchanged registration/producer rejection, native receipt binding,
and the saved scoring/comfort/witness regressions. Detailed results and original
failure hashes are retained in the accompanying evidence report.

Before new live qualification, publish the scorer correction and freeze an
audited continuation/grader contract that preserves the original three captures
and the original NOT_MET grade. Do not silently rebaseline the registration or
retry the unchanged failed drive. The 21 untouched cases still need actual
registered captures in the separately authorized overnight window, with the
protected maintenance window and 08:00 stop unchanged. Do not resume the old
stopped worker with its old grader.

Only a complete matching 24-case qualification and the existing driving gates
unlock enabled native multi-lane traffic-exit tests. B05 remains current-speed
coordinated exits; the 13m/s ceiling and simulator/assistance disclosures remain.
B12 higher speed is a separate milestone.
