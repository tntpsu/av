# SSD migration preparation

Prepared December 12, 2026. Status: inventory ready; drive not connected. No recordings moved or deleted.

The current priority remains B05 exit coordination before B06 on-ramp execution. Its first enabled native design capture is NOT_MET and remains preserved. A new SSD supplies capacity, not a driving pass.

| Evidence group | HDF files | Logical GiB |
| --- | ---: | ---: |
| active_regression_and_recording_pool_preserve | 225 | 32.17 |
| current_failed_enabled_capture_preserve | 1 | 0.32 |
| development_evidence_review_references | 22 | 4.67 |
| legacy_startup_checks_review_before_retirement | 154 | 3.10 |
| source_bound_workspace_evidence_preserve | 2436 | 451.74 |
| training_and_validation_archive | 429 | 91.83 |

These totals include APFS shared copies. They do not predict reclaimed internal space or the capacity needed to preserve clones on another volume. Sidecars, models, source bundles and player backups add further storage beyond this HDF inventory.

## Migration sequence when the SSD is connected

1. Identify the actual mounted destination and available capacity; do not overwrite, erase or reformat an existing volume without an explicit decision.
2. Copy complete archive cohorts with adjacent sidecars, metadata and provenance first. Keep source-bound workspace paths and the active regression pool intact during this first pass. Preserve failed captures and frozen executable/model/source evidence.
3. For each cohort, save a relative-path manifest, compute source SHA-256 checksums, copy, then independently hash every destination file and compare paths, counts, sizes and checksums. Read representative HDF metadata and sidecars on the destination. This inventory has not yet done those whole-library checksums.
4. Only after verification, select an explicitly reviewed source-retirement list. Do not delete files just because names, ages or folder sizes look redundant. Measure actual free-space change after retirement; logical sizes are insufficient on APFS.
5. Configure new broad-campaign outputs to an explicit SSD directory. Test the actual destination volume and keep the per-capture reservation/live reserve protection. A missing SSD or broken destination link must refuse acquisition. Keep small code/CI outputs on the internal disk.
6. Freeze the next executable candidate and complete its targeted tests before scheduling the full release campaign. The existing release draft contains 118 captures before additional coordination families, about 38.23 GiB of conservative raw capture budget plus a 15 GiB reserve, sidecars and other outputs. Refresh this estimate against the finalized case registry.

No source retirement, destination switch or release capture is authorized or performed merely by generating this plan. Normal selective design validation remains distinct from full milestone qualification.
