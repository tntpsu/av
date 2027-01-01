# Departure command binding · January 1, 2027

The four C37 awake designs passed. The first independent case, close-ahead departure, stopped on the mechanism check. The original drive remains a failure and is excluded from future qualification credit. All 50,307 forecast comparisons were within the registered bounds. Whole-drive monitoring reported one native commitment but its command never appeared at a physics step.

| Simulated time (s) | Event |
|---:|---|
| 286.079899 | Unity accepted target-lane camera command 9412. Its original deadline was 286.199899 s. |
| 286.099899 | The input update copied 9412. Unity then received and copied interframe command 9413 for the same target and deadline. |
| 286.119899 | Physics consumed 9413. The previous receipt still identified 9412. |

The experiment now reserves the single departure at permission time. Before execution, only current, same-session, increasing target commands with independent clearance and valid deadlines may join that reservation. A replacement cannot extend the first deadline. A return keeps its own authority and closes the reservation to new targets. The first matching unsuppressed fixed-step physics event binds the identity and time. No receipt, copy, fallback, or subsequent continuation can claim the first use. No scoring, prediction, vehicle command or safety threshold was changed.

The original raw recording has SHA-256 `250689ca6e0b94d5b89bd76df13319a25e173240c22496ad0d9f3d1ad70aa014`. Preserve the original mechanism report and stop. No reassignment of the old evidence is valid.

All 332 EditMode tests passed, including 13 new cases. The native source tree is `a04437655cf495852ab20bf0f383f9215fddcf62`. The compressed XML, receipt and original file hashes are retained here. Fresh player, source, CI, development and independent evidence are required before release.
