# C32 offline straight-chart revalidation

Overnight qualification **did not finish**. All four C32 awake design drives
passed. Of the 24 independent cases, two passed, the third was NOT_MET, and
21 were not run. The original campaign remains stopped with all artifacts intact.
No qualification receipt or driving release has been issued.

| Completed independent recording | Original result | Corrected offline prediction / mechanism | Future points | Bound violations |
| --- | --- | --- | ---: | ---: |
| close ahead departure core | PASS | PASS / PASS | 50,003 | 0 |
| close ahead keep core | PASS | PASS / PASS | 61,862 | 0 |
| close ahead keep coupled | NOT_MET: phase 4 not scored | PASS / PASS | 62,880 | 0 |

The coupled case has a straight 2100m segment followed by another collinear
straight 5900m segment, split by a speed change. The original grader incorrectly
ended its body-truth chart at 2100m. The corrected chart reaches 8000m, while
preserving road/curvature/geometric boundaries. The previously excluded recovery
phase now scores under the original limits. The mechanism grade includes all
four required phases. This correction adds coverage; it changes no numerical
error allowance, source selection, duration, case, controller or native behavior.

`comparison.json` confirms the two control future-error files are byte-identical
and all original raw HDF and assessment hashes remain unchanged. The original
frozen collector independently rechecked its full source closure, registration,
acquisition manifest and three capture receipts before offline revalidation.
Those bindings are retained in `original-audit.json`. The preserved original
STOP hash is included; no stopped worker has been resumed.

All 66 model sources and 212 native preparation inputs match the frozen C32
producer exactly. The exact original source/binary-bound C actor kernel was
reused. The response analyzer's explicit frozen-source-root option checks all
original pins and marks offline revalidation; whole-campaign qualification still
checks its own complete source/grader closure and all required cases.

Validation already completed:

- 234 affected analyzer, registration, collector, receipt and response tests pass.
- 83 full saved-recording scoring, comfort and golden-witness tests pass.
- 23 focused chart tests pass, including camera/native receipt positions,
  speed-only splits, road transitions, curved or discontinuous charts and grades.
- Runbook synchronization and `git diff --check` pass.

The first new chart fixture run had 19 pass / 4 fail because the synthetic
fixture retained the original track hash after changing its YAML. The fixture
hash was corrected; production source checks remain unchanged. The first offline
startup correctly rejected a Python reference backend in place of the original
C actor kernel. Its original error is retained in `revalidation-failed-case.log`;
the exact original binary/manifest was then reused. An early broader check skipped
52 golden tests before existing saved fixtures were linked; the subsequent
83-pass scoring/comfort/witness run resolved that missing-fixture coverage.

Offline scripts are included as `.py.txt` audit copies; they are not unattended
capture jobs. Detailed new prediction/error JSON remains at the hashed original
analysis locations in `original-location-prediction-artifacts.json`. Do not load
archived controller pickles to reproduce this analysis; the scripts consume
original primitive HDF/JSON and intact source/receipt bindings only.

Next: finish the required code checks, publish the scorer fix, and freeze an
audited scorer-only continuation contract before the remaining 21 actual
overnight captures. Preserve the original NOT_MET; do not silently rebaseline
registration pins or retry the unchanged failed drive. Enabled multi-lane
traffic-exit tests require a complete matching qualification receipt first.
