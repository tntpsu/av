# C12 targeted model and traffic-exit results

Runtime `dd5b6cc0e8232998978beab93664d742156459f9`, [draft PR27](https://github.com/tntpsu/av/pull/27). **Targeted design PASS; full B05 qualification pending.**

Six fresh model checks pass with 33,620 correlated future observations and zero envelope violations. All four matched traffic-exit arms pass, using the original 120 s duration and 24 actors. Every raw HDF and recorded sidecar hash was reverified after acquisition. Receipts, full original physical/scoring reports, model checks, qualification, source plans and actual CI291 evidence are retained here; large raw/source bundles stay at their original SSD/workspace paths. No pickle was loaded for publication.

| Cell | Original whole-drive grade | Camera availability | Commit route station | Current-gap confirmation | Independent full replay |
| --- | --- | ---: | ---: | ---: | ---: |
| Awake enabled | PASS | 99.2813% | 515.15 m | 3.20 s | 5.5 s |
| Awake off | PASS | 99.7557% | 550.49 m | Original owner | Original 4.2 s timing replay |
| Asleep enabled | PASS | 99.6837% | 514.67 m | 3.28 s | 5.5 s |
| Asleep off | PASS | 100% | 550.43 m | Original owner | Original 4.2 s timing replay |

Both enabled drives slow from about 8.0 to 6.0 m/s and let the same initially blocking actor20 pass. All five empirical uncertainty coverages are 100%, all scored layers are at least 99.66%, exactly one 1→2 commit is independently replayed, and each car physically exits with no graded collision/boundary violation. The enabled commitments occur about 27 m before the old navigation window; the off controls also pass with later commitments. This is source-qualified targeted evidence, not an estimate of a general failure rate.

The current measured-gap clock retains its existing one-second requirement. A fresh full primary and independent recovery pass is required at departure. The recorded full-pass continuity before these commits is zero: the first currently passing forecast can depart after measured-gap confirmation, without an added future-forecast dwell. Blocked/stale candidates still cannot authorize new coordinated departure. Every numerical gate and earlier failed verdict is retained; C11 and C10 do not gain retrospective credit.

These results also exercise the C11 logical-decision/actual-sent-target separation on real native committed events; original decision/reference/transport/replay gates pass. Simulator GNSS/map context, simulated own sensors and ground-truth lane-table front/side/rear assistance remain explicit. This is not real side/rear sensing evidence.

Remaining B05 work: other causal/control families, two unbound multi-lane/curved preparation families, frozen full release, default/rollback and final publication gates. B06 has not started; defaults and main are unchanged. Runtime CI291 passes; exact publication-head CI follows this data/documentation commit. See [summary.json](summary.json). Existing NumPy/scoring startup warnings remain in the original grade logs; publication trims trailing whitespace only and records both hashes.
