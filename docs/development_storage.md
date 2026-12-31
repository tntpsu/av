# Storage for AV development runs

The original HDF5 recording remains in the location set by its acquisition contract. Raw failures, interruptions, qualification, holdouts, training material and unrecognized studies have no automated expiration date. Keep the SSD mounted when using files that live on it.

## Development diagnostics

For a valid, complete, explicitly non-qualifying selective slowing or paired exit study, the collector can compact forecast inputs and JSON outputs after the drive into `<recording>.coordination/predictions-v1.zip`. It preserves the remaining capture budget and free-space floor. Neither compression nor cleanup runs on the driving loop.

The original and packed bytes must have matching SHA-256 hashes for every member before redundant loose files can be pruned. A partial pair, insufficient space, unmatched file or previous bundle leaves the loose inputs in place. The prediction reader accepts loose and packed files, verifies their original recording hashes and never deserializes saved controllers. Older software may require loose files. With sufficient free space, run `python -m tools.development_storage --restore /absolute/path/recording_YYYYMMDD_HHMMSS.h5` from this checkout. Restore preserves the bundle and refuses conflicting files.

## Duplicate retention

Use `python -m tools.nightly.development_retention --workspace /absolute/path/to/workspace` to preview. With `--apply` the tool may replace an older redundant standalone workspace mirror with a link to its independently verified, byte-identical SSD file. It never expires the SSD original. The scope is a standalone bridge log or standalone recording copy in a completed Unity study. No training pool, live repo, qualification tree or non-passing run is selected. A recording with adjacent prediction files stays independent.

Keep at least the last 14 days and the three most recent passing studies per maneuver, display setting, world and domain. Place a file named `KEEP` in the study, capture root or case folder to exclude it. Unreadable or missing proof blocks cleanup. A grade must match the plan, study inputs, acquisition, recording, timing and motion results. The job skips an unavailable SSD and respects the existing nightly lock. The 127 GiB warning is for the current 28-drive budget with its 15 GiB reserve. The actual capture guard remains authoritative.
