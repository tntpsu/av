# C30 recovery prerequisite — source trace and diagnostic

The existing recovery owner and the first geometry diagnostic are checked. The actual reachable-return goal remains **NOT MET**: no cancellation was requested or physically executed. Runtime/native/model/configuration and all gates are unchanged.

Twenty existing focused recovery checks pass, including early reachable abort, late continuation, mirror symmetry, the tracking reserve and both kinematic/dynamic harness plants. They test the existing implementation; they do not qualify a new return interface or a response-aware exit.

Both completed C29 departure recordings and the exact executed public path JSONs were checked against the published artifact hashes. Only HDF5/JSON was read. Archived controller snapshots were never deserialized. The source helper and complete per-frame results are included for reproduction.

| Display | Changing frames | Last reference-reachable sample | Last sample after additional debit | First reference-unreachable sample |
| --- | --- | --- | --- | --- |
| awake | 111 | 1.24 s | 1.02 s | 1.28 s |
| asleep | 115 | 1.18 s | 1.04 s | 1.26 s |

Times are elapsed from the recorded path commitment, with no interpolation between camera samples. The additional debit subtracts the existing delivery-inclusive camera clearance uncertainty and observed reference tracking offset, on top of the unchanged 0.20 m tracking reserve. It is a sensitivity diagnostic, not a measured-state dynamic reachable set. It does not propagate lateral velocity uncertainty or actuator state through the return. No runtime threshold or fixed timeout is inferred from this table.

The production return is derived from the path's offset/slope/curvature at the current camera station and the existing acceleration budget. The planner currently receives no cancellation intent and invokes return only for an unsafe MOBIL traffic term. Its normal two-phase path then supplies all writers; response forecasting already recognizes executed recovery and cancel-at-source. The experiment's native owner accepts origin-lane targets through ordinary command/deadline checks, but that is not independent proof of an executed return.

Next implementation decision: derive the measured own-state/uncertainty/actuator support needed to use that return safely. Only then add a source-bound development cancellation request through the existing planner. Keep every named actor, independent full-horizon clearance, original lateral/source/model-error gates and continuation/refusal controls. Do not synthesize a hazard, change actor motion or introduce a second control owner. [Detailed C30 plan](../../../../docs/plans/response-return-c30-2026-12-18.md).

The archived helper text retains the original workspace/checkouts and raw-file paths. Reproduce from `/Users/philtullai/Documents/Codex/2026-12-04/can-u-find-out-av-project/characterize_c30_return.py` with the recorded source checkout and verified SSD inputs available; the text archive is not an installed standalone command.

The existing coordinated assessment already has continuous polynomial/phase/body enclosures and recovery-lane containment with a supplied uncertainty tube. Reuse that owner when resolving measured-state support; this diagnostic does not introduce a separate clearance gate.
