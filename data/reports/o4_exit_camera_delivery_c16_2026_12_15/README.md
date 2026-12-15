# Exit camera delivery and recording completion

The earlier actor-15 candidate remains NOT_MET: its asleep braking drive failed the original camera/source and future-error gates. CI293 also exposed an independent recorder shutdown race. All original evidence remains preserved in the preceding radar report; the native capture had no logged recorder close error.

Three bounded fixes are now reviewable:

- Recorder shutdown waits for its live writer before finalizing HDF5 metadata and closing the file. A failed join propagates instead of claiming completion. Two deterministic real-writer regressions fail on the old source; 29 recorder checks pass. The outer acquisition watchdog still bounds a stuck capture.
- Each image fit prepares its fixed camera/gravity projection terms once, and shares the exact pose transform across its observed boundaries. Cache lifetime is one fit; signed zero and the original operation order are retained. All solve budgets, hypotheses, uncertainty and control gates stay fixed. 3,600 projection/Jacobian cases are bit-exact; five paired synthetic component runs preserve every estimator output and reduce median component time by 8.438%. This benchmark is not native delivery qualification.
- Suppressed native commands retain their cause identity for a later expiry event. Any suppression still prevents fresh physics-source availability and fresh input events. Two new native tests exercise earlier-stale/later-camera expiry and new-command restoration. Fresh Unity EditMode results are 51/51 PASS; Editor/build changed no tracked native source.

All 135 focused Python checks pass. The private native player was rebuilt from the changed source. Full Python, isolated timing, scoring/comfort and exact-head hosted CI precede fresh driving credit. Six new actor-15 shadow checks must pass the original error, count, horizon, first-command, physical, camera/source, uncertainty, comfort and scoring gates before enabled refusal/recovery checks. Do not retry a functional failure unchanged. B05 remains active before on-ramps; bounded open/hold/close traffic reactions follow its remaining baseline. No merge or default promotion.
